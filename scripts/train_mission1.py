"""
Production CLI Training Script for Mission 1 Detectors (`YOLO11l-P2`, `YOLO11x-P2`, `RT-DETR-l`).

Features:
  - `--arch` presets: `yolo11l_p2` (default, 1088px sliced), `yolo11x_p2`, `rtdetr_l` (1088px full),
    or `custom` (`--model` / `--pretrained-backbone`).
  - Auto-safe batch sizing (`--batch 0`) calibrated to GPU VRAM (batch=2 on 8 GB RTX 5050 to avoid
    10.3 GiB WDDM paging; batch=8 on 15+ GB Colab T4/L4).
  - Small-batch `BatchNorm2d` stabilization (`--bn-safe`, auto-enabled when `batch <= 4`):
      * Keeps frozen backbone BNs in `.eval()` during Stage-1 warmup.
      * Sets trainable BN momentum=0.005 during fine-tuning (~effective batch=32 stats).
      * Locks all BNs in `.eval()` during the final `close_mosaic` epochs.
  - 2-stage training (`--warmup-epochs 10` frozen backbone -> `--epochs 80` unfrozen) + automatic
    `last.pt` resume (`--auto-resume`) + optional Google Drive checkpoint sync (`--sync-ckpt-dir`).
  - Spec multi-modal GPU batch augmentations (`--spec-augs`: pseudo-thermal, Spec Fig. 3 blur/dead
    pixels, fog/rain/evening darkening).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ultralytics import RTDETR, YOLO
from ultralytics.utils.torch_utils import strip_optimizer

from aviation_ai.mission1.augmentations import apply_spec_batch_augmentations
from aviation_ai.models import BiFPN_Add, CoordAttn, register_ultralytics_modules
from colab_resume_helper import inspect_checkpoint_status, pull_newer_checkpoint, push_checkpoints

ARCH_PRESETS = {
    "yolo11l_p2": {
        "model": str(ROOT / "configs" / "models" / "yolo11l-p2.yaml"),
        "pretrained": "yolo11l.pt",
        "imgsz": 1088,
        "freeze_layers": 11,
        "is_rtdetr": False,
        "default_name": "yolo11l_p2_1088",
    },
    "yolo11x_p2": {
        "model": str(ROOT / "configs" / "models" / "yolo11x-p2.yaml"),
        "pretrained": "yolo11x.pt",
        "imgsz": 1088,
        "freeze_layers": 11,
        "is_rtdetr": False,
        "default_name": "yolo11x_p2_1088",
    },
    "rtdetr_l": {
        "model": "rtdetr-l.pt",
        "pretrained": "",
        "imgsz": 1088,
        "freeze_layers": 0,
        "is_rtdetr": True,
        "default_name": "rtdetr_l_1080p",
    },
}


def resolve_local_pt(pt_name_or_path: str) -> Path | None:
    if not pt_name_or_path:
        return None
    p = Path(pt_name_or_path)
    if p.is_file():
        return p
    for base in (ROOT, ROOT.parent, Path.cwd()):
        cand = base / pt_name_or_path
        if cand.is_file():
            return cand
    return None


def auto_safe_batch_size(arch: str, device: str, requested_batch: int) -> int:
    if requested_batch > 0:
        return requested_batch
    if device == "cpu" or not torch.cuda.is_available():
        return 2
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    if vram_gb <= 9.0:
        # RTX 5050 Laptop (8 GiB): bs=2 stays ~5.3 GiB, avoiding WDDM paging cliff at bs=4
        return 2
    if vram_gb <= 13.5:
        return 4 if arch != "yolo11x_p2" else 2
    # Colab T4 (15 GiB) / L4 / A100
    return 4 if arch == "yolo11x_p2" else 8


def _read_best_map50_from_csv(csv_path: Path) -> float:
    if not csv_path.is_file():
        return -1.0
    best_val = -1.0
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cleaned = {k.strip(): v for k, v in row.items() if k is not None}
                raw = cleaned.get("metrics/mAP50(B)")
                if raw is not None:
                    best_val = max(best_val, float(raw))
    except Exception:
        pass
    return best_val


def _cap_batch_gt_instances(batch: dict, max_gt_per_image: int) -> dict:
    """Cap per-image ground-truth instances in a collated batch, keeping rare classes first."""
    if max_gt_per_image <= 0:
        return batch
    if not all(k in batch for k in ("batch_idx", "cls", "bboxes")):
        return batch
    batch_idx = batch["batch_idx"].view(-1)
    if batch_idx.numel() <= max_gt_per_image:
        return batch

    cls_flat = batch["cls"].view(-1)
    kept_parts: list[torch.Tensor] = []
    changed = False
    for img_id in batch_idx.unique(sorted=True):
        img_indices = torch.nonzero(batch_idx == img_id, as_tuple=False).reshape(-1)
        if img_indices.numel() <= max_gt_per_image:
            kept_parts.append(img_indices)
            continue
        changed = True
        rare = img_indices[cls_flat[img_indices] != 0]
        common = img_indices[cls_flat[img_indices] == 0]
        if rare.numel() >= max_gt_per_image:
            perm = torch.randperm(rare.numel(), device=rare.device)[:max_gt_per_image]
            kept_parts.append(rare[perm])
        else:
            rem = max_gt_per_image - rare.numel()
            perm = torch.randperm(common.numel(), device=common.device)[:rem]
            kept_parts.append(torch.cat([rare, common[perm]]))

    if not changed:
        return batch

    keep = torch.sort(torch.cat(kept_parts)).values
    out = dict(batch)
    out["cls"] = batch["cls"][keep]
    out["bboxes"] = batch["bboxes"][keep]
    out["batch_idx"] = batch["batch_idx"][keep]
    return out


def attach_training_callbacks(
    model_obj: Any,
    batch_size: int,
    bn_safe: bool,
    spec_augs: bool,
    close_mosaic: int,
    sync_ckpt_dir: Path | None,
    sync_tag: str,
    freeze_all_bn: bool = False,
    lock_accumulate: bool = False,
    vram_guard_gib: float = 0.0,
    max_gt_per_image: int = 0,
) -> None:
    """Attach BN stabilization (hooked after _model_train), warmup accumulation lock, WDDM VRAM guard, GT cap, Spec GPU augmentations, and mAP@50/ckpt sync."""

    def _apply_bn_policy(trainer: Any) -> None:
        if not bn_safe:
            return
        cur_epoch = int(getattr(trainer, "epoch", 0))
        tot_epochs = int(getattr(trainer, "epochs", 1))
        freeze_n = int(getattr(trainer.args, "freeze", 0) or 0)
        lock_all_bn = freeze_all_bn or (close_mosaic > 0 and cur_epoch >= max(1, tot_epochs - close_mosaic))

        for m in trainer.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                is_frozen = (m.weight is not None and not m.weight.requires_grad)
                if lock_all_bn or (freeze_n > 0 and is_frozen):
                    m.eval()
                elif batch_size <= 4:
                    m.momentum = 0.005

    def _on_train_start(trainer: Any) -> None:
        save_dir = Path(getattr(trainer, "save_dir", "."))
        wdir = Path(getattr(trainer, "wdir", save_dir / "weights"))
        if (wdir / "best_map50.pt").is_file():
            trainer._aviation_best_map50 = _read_best_map50_from_csv(save_dir / "results.csv")
        else:
            trainer._aviation_best_map50 = -1.0

        if (spec_augs or lock_accumulate or vram_guard_gib > 0.0 or max_gt_per_image > 0) and not getattr(trainer, "_aviation_preprocess_hooked", False):
            orig_preprocess = trainer.preprocess_batch
            guard_state = {"cooldown": 0}
            guard_bytes = int(vram_guard_gib * (1024 ** 3))

            def _wrapped_preprocess(batch: dict) -> dict:
                if vram_guard_gib > 0.0 and torch.cuda.is_available():
                    if guard_state["cooldown"] > 0:
                        guard_state["cooldown"] -= 1
                    elif torch.cuda.memory_reserved() > guard_bytes:
                        torch.cuda.empty_cache()
                        guard_state["cooldown"] = 64
                if lock_accumulate and getattr(trainer.model, "training", True):
                    nbs = int(getattr(trainer.args, "nbs", 64) or 64)
                    bs = max(1, int(getattr(trainer, "batch_size", batch_size) or batch_size))
                    trainer.accumulate = max(1, int(round(nbs / bs)))
                out = orig_preprocess(batch)
                if max_gt_per_image > 0 and getattr(trainer.model, "training", True):
                    out = _cap_batch_gt_instances(out, max_gt_per_image)
                if spec_augs and getattr(trainer.model, "training", True) and "img" in out:
                    out["img"] = apply_spec_batch_augmentations(out["img"])
                return out

            trainer.preprocess_batch = _wrapped_preprocess
            trainer._aviation_preprocess_hooked = True
            if spec_augs:
                print("[Train] Spec multi-modal GPU batch augmentations active.", flush=True)
            if lock_accumulate:
                print("[Train] Warmup accumulation lock active (keeping effective batch=nbs during warmup).", flush=True)
            if vram_guard_gib > 0.0:
                print(f"[Train] WDDM VRAM guard active (empty_cache when reserved > {vram_guard_gib:.2f} GiB, cooldown=64 batches).", flush=True)
            if max_gt_per_image > 0:
                print(f"[Train] RT-DETR per-image GT cap active (max_gt_per_image={max_gt_per_image}, rare-class priority).", flush=True)

        if bn_safe and not getattr(trainer, "_aviation_bn_hooked", False):
            # Ultralytics calls `self._model_train()` AFTER `on_train_epoch_start`, which resets
            # every BatchNorm2d back to `.train()`. Wrap `_model_train` so our BN policy runs AFTER it!
            orig_model_train = trainer._model_train

            def _wrapped_model_train() -> None:
                orig_model_train()
                _apply_bn_policy(trainer)

            trainer._model_train = _wrapped_model_train
            trainer._aviation_bn_hooked = True
            mode_tag = "ALL BatchNorm2d locked in .eval() (small-batch fine-tune)" if freeze_all_bn else f"frozen-BN + momentum=0.005 (batch={batch_size})"
            print(f"[Train] BatchNorm2d stabilization active: {mode_tag}.", flush=True)

    def _on_fit_epoch_end(trainer: Any) -> None:
        cur_map50 = float((getattr(trainer, "metrics", None) or {}).get("metrics/mAP50(B)", -1.0))
        prev_best = float(getattr(trainer, "_aviation_best_map50", -1.0))
        if cur_map50 > 0.0 and cur_map50 >= prev_best:
            trainer._aviation_best_map50 = cur_map50
            wdir = Path(trainer.wdir)
            last_pt = Path(getattr(trainer, "last", wdir / "last.pt"))
            best_map50_pt = wdir / "best_map50.pt"
            if last_pt.is_file():
                shutil.copy2(last_pt, best_map50_pt)
                try:
                    strip_optimizer(str(best_map50_pt))
                except Exception:
                    pass
                print(f"[Best mAP@50] Saved {best_map50_pt} (mAP@50={cur_map50:.5f})", flush=True)
                if sync_ckpt_dir is not None:
                    push_checkpoints(wdir, sync_ckpt_dir, sync_tag)

    def _on_model_save(trainer: Any) -> None:
        if sync_ckpt_dir is not None:
            push_checkpoints(Path(trainer.wdir), sync_ckpt_dir, sync_tag)

    model_obj.add_callback("on_train_start", _on_train_start)
    model_obj.add_callback("on_fit_epoch_end", _on_fit_epoch_end)
    if sync_ckpt_dir is not None:
        model_obj.add_callback("on_model_save", _on_model_save)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Mission 1 detector cleanly (RTX 5050 & Colab T4).")
    parser.add_argument(
        "--arch",
        choices=["yolo11l_p2", "yolo11x_p2", "rtdetr_l", "custom"],
        default="yolo11l_p2",
        help="Architecture preset (default: yolo11l_p2).",
    )
    parser.add_argument("--model", type=str, default="", help="Custom YAML/.pt path when --arch custom.")
    parser.add_argument("--pretrained-backbone", type=str, default="", help="Pretrained .pt checkpoint override.")
    parser.add_argument(
        "--data",
        type=str,
        default=str(ROOT / "configs" / "data_teknofest_spec.yaml"),
        help="Dataset YAML (use data_1088_sliced.yaml for yolo11l_p2, data_1080p_full.yaml for rtdetr_l).",
    )
    parser.add_argument("--warmup-epochs", type=int, default=10, help="Stage-1 frozen-backbone epochs (0 to skip).")
    parser.add_argument("--epochs", type=int, default=25, help="Stage-2 fine-tune/polish epochs (default: 25 for smooth cosine decay).")
    parser.add_argument("--init-weights", type=str, default="", help="Optional .pt checkpoint to initialize Stage 2 directly (skips Stage 1 warmup).")
    parser.add_argument("--stage2-freeze", type=int, default=3, help="Early backbone layers to freeze in Stage 2 for YOLO P2 (default: 3 locks Layers 0-2 stem; 0 unfreezes all).")
    parser.add_argument("--stage2-lr0", type=float, default=0.00005, help="Stage-2 AdamW initial learning rate when starting from Stage 1 / --init-weights (default: 5e-5).")
    parser.add_argument("--imgsz", type=int, default=0, help="Image size (0 = preset default 1088).")
    parser.add_argument("--batch", type=int, default=0, help="Batch size (0 = auto-safe for GPU VRAM).")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rect", action="store_true")
    parser.add_argument("--cos-lr", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable AMP (default: auto True for YOLO, False for RT-DETR).")
    parser.add_argument("--bn-safe", action=argparse.BooleanOptionalAction, default=None, help="Force/disable BN stabilization.")
    parser.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=True, help="Resume incomplete last.pt automatically.")
    parser.add_argument("--sync-ckpt-dir", type=Path, default=None, help="Optional Drive folder to sync last.pt/best.pt every epoch.")
    parser.add_argument("--spec-augs", action=argparse.BooleanOptionalAction, default=True, help="Enable TEKNOFEST multi-modal/weather augmentations.")
    parser.add_argument("--project", type=str, default=str(ROOT / "runs" / "mission1"))
    parser.add_argument("--name", type=str, default="")
    parser.add_argument("--resume", action="store_true", help="Explicitly force resume on existing last.pt.")
    parser.add_argument("--dry-run", action="store_true", help="Build model, test callbacks & 1 GPU step, then exit.")
    return parser.parse_args()


def _instantiate_model(cfg_or_pt: str, is_rtdetr: bool):
    return RTDETR(cfg_or_pt) if is_rtdetr else YOLO(cfg_or_pt)


def _sum_tensor_means(obj: Any) -> torch.Tensor | None:
    losses: list[torch.Tensor] = []
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point() and obj.numel() > 0 and obj.requires_grad:
            losses.append(obj.float().mean())
    elif isinstance(obj, dict):
        for v in obj.values():
            sub = _sum_tensor_means(v)
            if sub is not None:
                losses.append(sub)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            sub = _sum_tensor_means(v)
            if sub is not None:
                losses.append(sub)
    return sum(losses) if losses else None


def _run_dry_check(model_path: str, pretrained_path: str, is_rtdetr: bool, imgsz: int, batch_size: int, bn_safe: bool, use_amp: bool, device: str) -> None:
    print("=" * 72, flush=True)
    print(f"[DRY RUN] model={model_path} | imgsz={imgsz} | batch={batch_size} | bn_safe={bn_safe} | amp={use_amp}", flush=True)
    model = _instantiate_model(model_path, is_rtdetr=is_rtdetr)

    local_pt = resolve_local_pt(pretrained_path)
    if local_pt is not None and not is_rtdetr:
        print(f"  Transferring matching COCO weights from: {local_pt}", flush=True)
        model.load(str(local_pt))
    elif pretrained_path:
        print(f"  Pretrained `{pretrained_path}` not present locally offline — skipping download in --dry-run.", flush=True)

    n_params = sum(p.numel() for p in model.model.parameters())
    bifpn_n = sum(1 for m in model.model.model if isinstance(m, BiFPN_Add))
    ca_n = sum(1 for m in model.model.model if isinstance(m, CoordAttn))
    print(f"  [Model Built] params={n_params:,} | BiFPN_Add={bifpn_n} | CoordAttn={ca_n}", flush=True)

    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        net = model.model.cuda().train()
        for p in net.parameters():
            p.requires_grad_(True)
        x = torch.randn(batch_size, 3, imgsz, imgsz, device="cuda")
        amp_ctx = torch.amp.autocast("cuda") if use_amp else contextlib.nullcontext()
        with amp_ctx:
            x_aug = apply_spec_batch_augmentations(x.clamp(0.0, 1.0))
            out = net(x_aug)
            loss = _sum_tensor_means(out)
            if loss is None:
                raise RuntimeError("No differentiable tensor found in dry-run forward output.")
        loss.backward()
        net.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        alloc_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        res_gb = torch.cuda.max_memory_reserved() / (1024.0 ** 3)
        print(f"  [GPU Pass OK] batch={batch_size} @ {imgsz}x{imgsz} -> alloc={alloc_gb:.2f} GiB, reserved={res_gb:.2f} GiB", flush=True)
    else:
        print("  [CPU Pass OK] Model verified on CPU.", flush=True)
    print("=" * 72, flush=True)


def main() -> None:
    args = parse_args()
    register_ultralytics_modules()

    if args.arch == "custom":
        if not args.model:
            raise ValueError("--model is required when --arch custom is selected.")
        model_cfg = args.model
        pretrained_ckpt = args.pretrained_backbone
        imgsz = args.imgsz if args.imgsz > 0 else 1088
        freeze_layers = 11 if not model_cfg.endswith(".pt") else 0
        is_rtdetr = "rtdetr" in Path(model_cfg).name.lower()
        run_name = args.name or "custom_mission1"
    else:
        preset = ARCH_PRESETS[args.arch]
        model_cfg = args.model or preset["model"]
        pretrained_ckpt = args.pretrained_backbone if args.pretrained_backbone else preset["pretrained"]
        imgsz = args.imgsz if args.imgsz > 0 else int(preset["imgsz"])
        freeze_layers = int(preset["freeze_layers"])
        is_rtdetr = bool(preset["is_rtdetr"])
        run_name = args.name or str(preset["default_name"])

    batch_size = auto_safe_batch_size(args.arch, args.device, args.batch)
    vram_guard_gib = 0.0
    max_gt_per_image = 0
    if is_rtdetr and args.device != "cpu" and torch.cuda.is_available():
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
        if total_vram_gb <= 9.0:
            vram_guard_gib = 7.25
            max_gt_per_image = 200
    bn_safe = bool(args.bn_safe) if args.bn_safe is not None else (batch_size <= 4)
    use_amp = bool(args.amp) if args.amp is not None else (not is_rtdetr)

    if args.dry_run:
        _run_dry_check(model_cfg, pretrained_ckpt, is_rtdetr, imgsz, batch_size, bn_safe, use_amp, args.device)
        return

    project_dir = Path(args.project)
    if is_rtdetr:
        close_mosaic = min(8 if args.epochs <= 50 else 10, max(0, args.epochs - 1))
    else:
        close_mosaic = min(6 if args.epochs <= 30 else 10, max(0, args.epochs - 1))

    common_kwargs: dict[str, Any] = {
        "data": args.data,
        "imgsz": imgsz,
        "batch": batch_size,
        "nbs": 64,
        "device": args.device,
        "workers": args.workers,
        "rect": args.rect,
        "cos_lr": args.cos_lr,
        "amp": use_amp,
        "project": str(project_dir),
    }
    if is_rtdetr:
        common_kwargs["deterministic"] = False
    if args.spec_augs:
        common_kwargs.update(
            {
                "mosaic": 0.5 if is_rtdetr else 1.0,
                "copy_paste": 0.30,
                "copy_paste_mode": "mixup",
                "scale": 0.35,
                "degrees": 15.0,
                "fliplr": 0.5,
                "flipud": 0.5,
                "hsv_v": 0.5,
                "hsv_s": 0.7,
                "close_mosaic": close_mosaic,
                "patience": 20 if is_rtdetr else 25,
            }
        )

    explicit_init: Path | None = None
    if args.init_weights:
        explicit_init = resolve_local_pt(args.init_weights)
        if explicit_init is None:
            raise FileNotFoundError(f"--init-weights checkpoint not found: {args.init_weights}")

    stage2_dir = project_dir / run_name
    stage2_wdir = stage2_dir / "weights"
    pull_newer_checkpoint(args.sync_ckpt_dir, stage2_wdir, run_name)
    stage2_last = stage2_wdir / "last.pt"
    stage2_status = inspect_checkpoint_status(stage2_last)

    # If Stage 2 is already in-progress (or explicitly --resume), jump directly to Stage 2 resume
    init_weights_for_stage2: str | None = None
    if (args.auto_resume and not args.init_weights and stage2_status["resumable"]) or args.resume:
        print(f"[Auto-Resume] Resuming Stage 2 from {stage2_last} (epoch={stage2_status['epoch']})", flush=True)
        model = _instantiate_model(str(stage2_last), is_rtdetr=is_rtdetr)
        attach_training_callbacks(
            model,
            batch_size,
            bn_safe,
            args.spec_augs,
            close_mosaic,
            args.sync_ckpt_dir,
            run_name,
            freeze_all_bn=bool(bn_safe and batch_size <= 4 and not is_rtdetr),
            lock_accumulate=bool(batch_size <= 4),
            vram_guard_gib=vram_guard_gib,
            max_gt_per_image=max_gt_per_image,
        )
        model.train(resume=True, device=args.device, workers=args.workers)
        return

    # Stage 1: Frozen-backbone warmup for newly-initialized P2 neck/head (or explicit --init-weights)
    if explicit_init is not None:
        print(f"[Stage 2 Init] Using explicit checkpoint -> {explicit_init} (skipping Stage 1 warmup)", flush=True)
        init_weights_for_stage2 = str(explicit_init)
    elif (not is_rtdetr) and freeze_layers > 0 and args.warmup_epochs > 0:
        warmup_name = f"{run_name}_warmup"
        warmup_wdir = project_dir / warmup_name / "weights"
        pull_newer_checkpoint(args.sync_ckpt_dir, warmup_wdir, warmup_name)
        warmup_last = warmup_wdir / "last.pt"
        warmup_best = warmup_wdir / "best.pt"
        w_status = inspect_checkpoint_status(warmup_last)

        if w_status["finished"] and warmup_best.is_file():
            print(f"[Stage 1] Warmup already complete -> using {warmup_best}", flush=True)
            init_weights_for_stage2 = str(warmup_best)
        elif args.auto_resume and w_status["resumable"]:
            print(f"[Stage 1] Resuming frozen warmup from {warmup_last}", flush=True)
            w_model = _instantiate_model(str(warmup_last), is_rtdetr=False)
            attach_training_callbacks(
                w_model, batch_size, bn_safe, args.spec_augs, 0, args.sync_ckpt_dir, warmup_name
            )
            w_model.train(resume=True, device=args.device, workers=args.workers)
            init_weights_for_stage2 = str(warmup_best if warmup_best.is_file() else warmup_last)
        else:
            print(f"[Stage 1] Frozen-backbone warmup ({args.warmup_epochs} epochs, freeze={freeze_layers})...", flush=True)
            w_model = _instantiate_model(model_cfg, is_rtdetr=False)
            if pretrained_ckpt:
                w_model.load(pretrained_ckpt)
            attach_training_callbacks(
                w_model, batch_size, bn_safe, args.spec_augs, 0, args.sync_ckpt_dir, warmup_name
            )
            warmup_kwargs = dict(common_kwargs)
            warmup_kwargs.update(
                {
                    "name": warmup_name,
                    "epochs": args.warmup_epochs,
                    "freeze": freeze_layers,
                    "lr0": 0.002,
                    "close_mosaic": 0,
                    "exist_ok": True,
                }
            )
            w_model.train(**warmup_kwargs)
            init_weights_for_stage2 = str(warmup_best if warmup_best.is_file() else warmup_last)

    # Stage 2: Full unfrozen fine-tuning
    print(f"[Stage 2] Full fine-tuning ({args.epochs} epochs, batch={batch_size}, imgsz={imgsz})...", flush=True)
    if init_weights_for_stage2 and Path(init_weights_for_stage2).is_file():
        model = _instantiate_model(init_weights_for_stage2, is_rtdetr=is_rtdetr)
    else:
        model = _instantiate_model(model_cfg, is_rtdetr=is_rtdetr)
        if pretrained_ckpt and not is_rtdetr:
            model.load(pretrained_ckpt)

    from_warmup = bool(init_weights_for_stage2 and Path(init_weights_for_stage2).is_file())
    attach_training_callbacks(
        model,
        batch_size,
        bn_safe,
        args.spec_augs,
        close_mosaic,
        args.sync_ckpt_dir,
        run_name,
        freeze_all_bn=bool(bn_safe and batch_size <= 4 and from_warmup and not is_rtdetr),
        lock_accumulate=bool(batch_size <= 4 and (from_warmup or is_rtdetr)),
        vram_guard_gib=vram_guard_gib,
        max_gt_per_image=max_gt_per_image,
    )
    stage2_kwargs = dict(common_kwargs)
    stage2_kwargs.update({"name": run_name, "epochs": args.epochs, "exist_ok": True})
    if from_warmup:
        # Gentle unfrozen fine-tuning / polish from Stage 1 or explicit checkpoint:
        # locks nbs=64 accumulation from step 1, preserves early P1/P2 stem filters when
        # stage2_freeze > 0, and keeps BatchNorm2d locked in .eval() at batch <= 4.
        stage2_kwargs.update(
            {
                "optimizer": "AdamW",
                "lr0": args.stage2_lr0,
                "lrf": 0.1,
                "warmup_epochs": 0.5,
                "warmup_bias_lr": args.stage2_lr0,
            }
        )
        if (not is_rtdetr) and args.stage2_freeze > 0:
            stage2_kwargs["freeze"] = args.stage2_freeze
    elif is_rtdetr:
        # Transformer detector fine-tuning: explicit AdamW (prevents auto->SGD spike),
        # FP32 amp=False + deterministic=False set in common_kwargs, and locked nbs=64 warmup.
        stage2_kwargs.update(
            {
                "optimizer": "AdamW",
                "lr0": 0.0001,
                "lrf": 0.05,
                "weight_decay": 0.0001,
                "warmup_epochs": 2.0,
                "warmup_bias_lr": 0.0001,
                "patience": 20,
            }
        )
    model.train(**stage2_kwargs)


if __name__ == "__main__":
    main()
