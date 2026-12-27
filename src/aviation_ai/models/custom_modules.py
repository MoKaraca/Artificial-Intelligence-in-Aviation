"""
Custom PyTorch modules and clean Ultralytics 8.x registration for Mission 1 YOLO11-P2 models.

Fixes legacy prototype flaws:
  1. Replaces redundant scalar-scaled Concat with true `BiFPN_Add` (Fast Normalized
     Weighted Addition with 1x1 projection alignment supporting 2-way and 3-way fusion).
  2. Makes `CoordAttn` auto-infer input/output channels from `ch[f]` so a single YAML
     template scales cleanly across n/s/m/l/x without hardcoded channel crashes.
  3. Registers classes in `ultralytics.nn.tasks`, `torch.serialization.add_safe_globals`,
     and `tasks._SafeLoad._registry` (Ultralytics 8.4+ restricted unpickling), avoiding
     `__main__` class pickling failures when saving and reloading `.pt` checkpoints.
"""

from __future__ import annotations

import ast
import contextlib
from typing import Iterable

import torch
import torch.nn as nn
import ultralytics.nn.tasks as tasks
from ultralytics.nn.modules.conv import Conv


class CoordAttn(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021) for positional ground-plane reweighting."""

    def __init__(self, inp: int, r: int = 16):
        super().__init__()
        self.inp = int(inp)
        self.r = int(r)
        mid = max(8, self.inp // self.r)

        self.conv_encode = nn.Sequential(
            nn.Conv2d(self.inp, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
        )
        self.conv_h = nn.Conv2d(mid, self.inp, kernel_size=1, bias=False)
        self.conv_w = nn.Conv2d(mid, self.inp, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        pool_h = x.mean(dim=3, keepdim=True)
        pool_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)

        combined = torch.cat([pool_h, pool_w], dim=2)
        encoded = self.conv_encode(combined)
        enc_h, enc_w = encoded.split([h, w], dim=2)

        attn_h = torch.sigmoid(self.conv_h(enc_h))
        attn_w = torch.sigmoid(self.conv_w(enc_w.permute(0, 1, 3, 2)))
        return x * attn_h * attn_w


class BiFPN_Add(nn.Module):
    """
    True BiFPN Fast Normalized Weighted Addition across 2 or 3 multi-scale inputs.

    Projects mismatched channels to `out_channels` via 1x1 Conv, learns non-negative
    normalized fusion weights `w_i = ReLU(w_i) / (sum(ReLU(w)) + eps)`, sums weighted
    inputs, and applies SiLU non-linearity so fusion weights cannot be trivially absorbed
    by downstream linear layers.
    """

    def __init__(self, in_channels: Iterable[int], out_channels: int, epsilon: float = 1e-4):
        super().__init__()
        in_list = [int(c) for c in in_channels]
        self.out_channels = int(out_channels)
        self.epsilon = float(epsilon)

        self.projs = nn.ModuleList(
            [
                nn.Identity() if c_in == self.out_channels else Conv(c_in, self.out_channels, k=1, s=1)
                for c_in in in_list
            ]
        )
        # Symmetry-broken initialization around 1.0
        init_w = torch.linspace(0.9, 1.1, steps=len(in_list), dtype=torch.float32)
        self.weight = nn.Parameter(init_w)
        self.act = nn.SiLU(inplace=True)

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        if len(inputs) != len(self.projs):
            raise ValueError(f"BiFPN_Add expected {len(self.projs)} inputs, got {len(inputs)}")
        w = torch.relu(self.weight)
        w = w / (w.sum() + self.epsilon)
        fused = sum(w[i] * proj(x) for i, (proj, x) in enumerate(zip(self.projs, inputs)))
        return self.act(fused)


def _attr_set(names: tuple[str, ...]) -> frozenset:
    items = []
    for name in names:
        obj = getattr(tasks, name, None)
        if obj is not None:
            items.append(obj)
    return frozenset(items)


def _custom_parse_model(d: dict, ch: int, verbose: bool = True):
    """Ultralytics-compatible parse_model extended cleanly for CoordAttn and BiFPN_Add."""
    uses_custom = any(
        m_name in ("CoordAttn", "BiFPN_Add")
        for _, _, m_name, _ in (d.get("backbone", []) + d.get("head", []))
    )
    orig_parse = getattr(tasks, "_orig_aviation_parse_model", None)
    if not uses_custom and orig_parse is not None:
        return orig_parse(d, ch, verbose=verbose)

    legacy = True
    max_channels = float("inf")
    nc, act, scales, end2end = (d.get(x) for x in ("nc", "activation", "scales", "end2end"))
    reg_max = d.get("reg_max", 16)
    depth, width, kpt_shape = (d.get(x, 1.0) for x in ("depth_multiple", "width_multiple", "kpt_shape"))
    scale = d.get("scale")
    if scales:
        if not scale:
            scale = next(iter(scales.keys()))
            tasks.LOGGER.warning(f"no model scale passed. Assuming scale='{scale}'.")
        depth, width, max_channels = scales[scale]

    safe_load_cls = getattr(tasks, "_SafeLoad", None)
    restricted = safe_load_cls.restricted() if safe_load_cls is not None else False
    if act:
        tasks.Conv.default_act = (
            safe_load_cls.activation(act) if (restricted and safe_load_cls is not None) else eval(act)
        )
        if verbose:
            tasks.LOGGER.info(f"{tasks.colorstr('activation:')} {act}")

    if verbose:
        tasks.LOGGER.info(f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<45}{'arguments':<30}")

    ch_list = [ch]
    layers, save, c2 = [], [], ch_list[-1]

    base_modules = _attr_set(
        (
            "Classify", "Conv", "ConvTranspose", "GhostConv", "Bottleneck", "GhostBottleneck",
            "SPP", "SPPF", "C2fPSA", "C2PSA", "DWConv", "Focus", "BottleneckCSP",
            "C1", "C2", "C2f", "C3k2", "RepNCSPELAN4", "ELAN1", "ADown", "AConv",
            "SPPELAN", "C2fAttn", "C3", "C3TR", "C3Ghost", "DWConvTranspose2d",
            "C3x", "RepC3", "PSA", "SCDown", "C2fCIB", "A2C2f",
        )
    ) | frozenset({torch.nn.ConvTranspose2d})

    repeat_modules = _attr_set(
        (
            "BottleneckCSP", "C1", "C2", "C2f", "C3k2", "C2fAttn", "C3", "C3TR",
            "C3Ghost", "C3x", "RepC3", "C2fPSA", "C2fCIB", "C2PSA", "A2C2f",
        )
    )

    detect_modules = _attr_set(
        (
            "Detect", "WorldDetect", "YOLOEDetect", "Segment", "Segment26",
            "YOLOESegment", "YOLOESegment26", "Pose", "Pose26", "OBB", "OBB26",
        )
    )

    c3k2_cls = getattr(tasks, "C3k2", None)
    a2c2f_cls = getattr(tasks, "A2C2f", None)
    c2f_cib_cls = getattr(tasks, "C2fCIB", None)
    c2f_attn_cls = getattr(tasks, "C2fAttn", None)
    classify_cls = getattr(tasks, "Classify", None)
    aifi_cls = getattr(tasks, "AIFI", None)
    hg_modules = _attr_set(("HGStem", "HGBlock"))
    hg_block_cls = getattr(tasks, "HGBlock", None)
    resnet_cls = getattr(tasks, "ResNetLayer", None)
    concat_cls = getattr(tasks, "Concat", None)
    segment_modules = _attr_set(("Segment", "YOLOESegment", "Segment26", "YOLOESegment26"))
    legacy_detect_modules = _attr_set(
        ("Detect", "YOLOEDetect", "Segment", "Segment26", "YOLOESegment", "YOLOESegment26", "Pose", "Pose26", "OBB", "OBB26")
    )
    depth_cls = getattr(tasks, "Depth", None)
    sem_seg_cls = getattr(tasks, "SemanticSegment", None)
    v10_detect_cls = getattr(tasks, "v10Detect", None)
    img_pool_cls = getattr(tasks, "ImagePoolingAttn", None)
    rtdetr_cls = getattr(tasks, "RTDETRDecoder", None)
    cb_linear_cls = getattr(tasks, "CBLinear", None)
    cb_fuse_cls = getattr(tasks, "CBFuse", None)
    tv_index_modules = _attr_set(("TorchVision", "Index"))

    for i, (f, n, m_name, raw_args) in enumerate(d["backbone"] + d["head"]):
        args = list(raw_args)
        m = (
            getattr(torch.nn, m_name[3:])
            if m_name.startswith("nn.")
            else getattr(__import__("torchvision").ops, m_name[16:])
            if m_name.startswith("torchvision.ops.")
            else getattr(tasks, m_name)
        )
        if restricted and not (isinstance(m, type) and issubclass(m, torch.nn.Module)):
            raise TypeError(tasks.emojis(f"ERROR ❌️ module '{m}' is not permitted under restricted loading."))

        local_ctx = {"nc": nc, "kpt_shape": kpt_shape, "reg_max": reg_max}
        for j, a in enumerate(args):
            if isinstance(a, str):
                with contextlib.suppress(ValueError, SyntaxError):
                    args[j] = local_ctx[a] if a in local_ctx else ast.literal_eval(a)

        n = n_ = max(round(n * depth), 1) if n > 1 else n
        if m in base_modules:
            c1, c2 = ch_list[f], args[0]
            if m is not classify_cls:
                c2 = tasks.make_divisible(min(c2, max_channels) * width, 8)
            if m is c2f_attn_cls:
                args[2] = int(max(round(min(args[2], max_channels // 2 // 32)) * width, 1) if args[2] > 1 else args[2])
                hidden_channels = int(c2 * (args[6] if len(args) > 6 else 0.5))
                args[1] = hidden_channels
            args = [c1, c2, *args[1:]]
            if m in repeat_modules:
                args.insert(2, n)
                n = 1
            if m is c3k2_cls:
                legacy = False
                if scale in {"m", "l", "x"}:
                    args[3:4] = [True]
            if m is a2c2f_cls:
                legacy = False
                if scale in {"l", "x"}:
                    args.extend((True, 1.2))
            if m is c2f_cib_cls:
                legacy = False
        elif m is CoordAttn:
            c1 = c2 = ch_list[f]
            r = args[0] if args else 16
            args = [c1, r]
        elif m is BiFPN_Add:
            in_chs = [ch_list[x] for x in f]
            c2 = tasks.make_divisible(min(args[0], max_channels) * width, 8)
            args = [in_chs, c2]
        elif m is aifi_cls:
            args = [ch_list[f], *args]
        elif m in hg_modules:
            c1, cm, c2 = ch_list[f], args[0], args[1]
            args = [c1, cm, c2, *args[2:]]
            if m is hg_block_cls:
                args.insert(4, n)
                n = 1
        elif m is resnet_cls:
            c2 = args[1] if args[3] else args[1] * 4
        elif m is torch.nn.BatchNorm2d:
            args = [ch_list[f]]
        elif m is concat_cls:
            c2 = sum(ch_list[x] for x in f)
        elif m in detect_modules:
            args.extend([reg_max, end2end, [ch_list[x] for x in f]])
            if m in segment_modules:
                args[2] = tasks.make_divisible(min(args[2], max_channels) * width, 8)
            if m in legacy_detect_modules:
                m.legacy = legacy
        elif m is depth_cls:
            args = [*args[:1], [ch_list[x] for x in f]]
        elif m is sem_seg_cls:
            args.append([ch_list[x] for x in f])
        elif m is v10_detect_cls:
            args.append([ch_list[x] for x in f])
        elif m is img_pool_cls:
            args.insert(1, [ch_list[x] for x in f])
        elif m is rtdetr_cls:
            args.insert(1, [ch_list[x] for x in f])
        elif m is cb_linear_cls:
            c2 = args[0]
            args = [ch_list[f], c2, *args[1:]]
        elif m is cb_fuse_cls:
            c2 = ch_list[f[-1]]
        elif m in tv_index_modules:
            c2 = args[0]
            args = [*args[1:]]
        else:
            c2 = ch_list[f]

        m_ = torch.nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)
        t = str(m)[8:-2].replace("__main__.", "")
        m_.np = sum(x.numel() for x in m_.parameters())
        m_.i, m_.f, m_.type = i, f, t
        if verbose:
            tasks.LOGGER.info(f"{i:>3}{f!s:>20}{n_:>3}{m_.np:10.0f}  {t:<45}{args!s:<30}")
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(m_)
        if i == 0:
            ch_list = []
        ch_list.append(c2)

    return torch.nn.Sequential(*layers), sorted(save)


def register_ultralytics_modules() -> None:
    """
    Idempotently register CoordAttn and BiFPN_Add with Ultralytics `tasks` and PyTorch
    safe serialization allow-lists so YAML construction and `.pt` reloads both succeed.
    """
    if getattr(tasks, "_aviation_ai_patched", False):
        return

    tasks.CoordAttn = CoordAttn
    tasks.BiFPN_Add = BiFPN_Add

    if not hasattr(tasks, "_orig_aviation_parse_model"):
        tasks._orig_aviation_parse_model = tasks.parse_model
    tasks.parse_model = _custom_parse_model

    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([CoordAttn, BiFPN_Add])

    safe_load_cls = getattr(tasks, "_SafeLoad", None)
    if safe_load_cls is not None:
        # Ultralytics >= 8.4.132 (_lock + dict _registry)
        if hasattr(safe_load_cls, "_lock") and hasattr(safe_load_cls, "_registry"):
            with safe_load_cls._lock:
                if safe_load_cls._registry is None:
                    safe_load_cls._registry = safe_load_cls._build()
                for cls in (CoordAttn, BiFPN_Add):
                    safe_load_cls._registry[f"{cls.__module__}.{cls.__qualname__}"] = cls
                    safe_load_cls._registry[f"ultralytics.nn.tasks.{cls.__name__}"] = (
                        cls,
                        f"ultralytics.nn.tasks.{cls.__name__}",
                    )
        # Ultralytics 8.4.118 (_globals allow-list)
        elif hasattr(safe_load_cls, "_globals"):
            if safe_load_cls._globals is None:
                safe_load_cls._globals = safe_load_cls._build()
            for cls in (CoordAttn, BiFPN_Add):
                for entry in (
                    cls,
                    (cls, f"{cls.__module__}.{cls.__qualname__}"),
                    (cls, f"ultralytics.nn.tasks.{cls.__name__}"),
                    (cls, f"custom_modules.{cls.__name__}"),
                ):
                    if entry not in safe_load_cls._globals:
                        safe_load_cls._globals.append(entry)

    tasks._aviation_ai_patched = True
