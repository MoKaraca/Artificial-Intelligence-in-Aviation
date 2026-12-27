r"""
TEKNOFEST 2026 Backbone & Neck Benchmark Runner (Spec-Compliant)
================================================================
Clean, VRAM-safe, reproducible benchmark script to test and select the best
YOLO11 backbone scale (`n`, `s`, `m`) and neck (`Stock P3-P5`, `P2`, `P2+BiFPN_Add`,
`P2+BiFPN_Add+CoordAttn`) on `yolo_dataset_clean_grouped` using Official TEKNOFEST
Spec Class IDs:
  0: vehicle | 1: human | 2: fcp (UAP) | 3: fal (UAI)

Two built-in benchmark modes:
  1) `--mode backbone` (default): Compares backbone scales (`n`, `s`, `m`) on the
     same neck (`--neck bifpn_ca` by default, or `stock` / `p2` / `bifpn`).
  2) `--mode neck`: Compares all 4 neck architectures at a fixed `--scale` (default `s`):
       - Stock YOLO11 (P3-P5)
       - YOLO11 + P2 (`YOLOp2.yaml`)
       - YOLO11 + P2 + True 3-Way BiFPN_Add (`yolo11-p2-bifpn.yaml`)
       - YOLO11 + P2 + True 3-Way BiFPN_Add + CoordAttn (`yolo11-p2-bifpn-ca.yaml`)

Key features:
  - Auto-computes safe per-model batch size for 8 GB laptop VRAM (preventing WDDM PCIe
    paging slowdowns) while keeping effective batch size `nbs=64` identical via gradient
    accumulation.
  - Optional `--subset-size N` (e.g., `--subset-size 5000`) builds a deterministic
    group-stratified training subset retaining 100% of rare `fcp`/`fal` frames for fast
    2-hour screening before training the winner on all 15,135 train images!
  - Evaluates strictly on `val` (leaving `test` 100% untouched for final evaluation)
    and supports optional `--val-imgsz` (e.g., `1280` or `1920` with `--val-rect`).

Examples (DO NOT RUN until ready):
  # Fast Stage-1 screening on 5,000 stratified train images (keeps 100% fcp/fal) at imgsz=960:
  .\.venv\Scripts\python.exe -u benchmark_models.py --mode backbone --scales n,s,m --neck bifpn_ca --epochs 25 --imgsz 960 --subset-size 5000

  # Neck ablation at scale 's' and imgsz=960:
  .\.venv\Scripts\python.exe -u benchmark_models.py --mode neck --scale s --epochs 25 --imgsz 960 --subset-size 5000

  # Dry-run check (builds models, transfers weights, tests GPU VRAM, starts NO training):
  .\.venv\Scripts\python.exe -u benchmark_models.py --dry-run --mode backbone --scales n,s,m --imgsz 960
"""

from __future__ import annotations

import os
import re
import csv
import time
import random
import tempfile
import argparse
from pathlib import Path
from collections import defaultdict

import yaml
import sys
import torch
import torch.nn as nn
import ultralytics.nn.tasks as _ultralytics_tasks
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from aviation_ai.models.custom_modules import (  # noqa: E402
    BiFPN_Add,
    CoordAttn,
    register_ultralytics_modules,
)


class BiFPN_Concat(nn.Module):
    """Legacy Stage-1 compatibility module for loading older `.pt` checkpoints."""

    def __init__(self, dimension: int = 1):
        super().__init__()
        self.d = dimension
        self.epsilon = 1e-4
        self.weight = nn.Parameter(torch.empty(2, dtype=torch.float32).uniform_(0.5, 1.5))

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        n = len(x)
        if self.weight.shape[0] != n:
            self.weight = nn.Parameter(torch.ones(n, dtype=torch.float32, device=x[0].device))
        w = torch.relu(self.weight)
        w = w / (w.sum() + self.epsilon)
        return torch.cat([x[i] * w[i] for i in range(n)], dim=self.d)


def setup_modules() -> None:
    """Register BiFPN_Add, CoordAttn, and legacy BiFPN_Concat cleanly with Ultralytics."""
    _ultralytics_tasks.BiFPN_Concat = BiFPN_Concat
    register_ultralytics_modules()


ROOT_DIR = REPO_ROOT
MODELS_CFG_DIR = REPO_ROOT / "configs" / "models"
DATASET_DIR = REPO_ROOT / "datasets" / "yolo_dataset_clean_grouped"
DATA_YAML = DATASET_DIR / "data.yaml"
RESULTS_DIR = REPO_ROOT / "runs" / "backbone_benchmark_results"

SPEC_CLASSES = ("vehicle", "human", "fcp", "fal")

NECK_SPECS = {
    "stock": {
        "suffix": "stock",
        "title": "Stock (P3-P5)",
        "yaml_template": None,  # uses built-in yolo11{scale}.yaml
        "has_p2": False,
        "expected_bifpn": 0,
        "expected_ca": 0,
    },
    "p2": {
        "suffix": "p2",
        "title": "P2 (PANet)",
        "yaml_template": MODELS_CFG_DIR / "YOLOp2.yaml",
        "has_p2": True,
        "expected_bifpn": 0,
        "expected_ca": 0,
    },
    "bifpn": {
        "suffix": "p2_bifpn",
        "title": "P2 + 3-Way BiFPN_Add",
        "yaml_template": MODELS_CFG_DIR / "yolo11-p2-bifpn.yaml",
        "has_p2": True,
        "expected_bifpn": 6,
        "expected_ca": 0,
    },
    "bifpn_ca": {
        "suffix": "p2_bifpn_ca",
        "title": "P2 + 3-Way BiFPN_Add + CoordAttn",
        "yaml_template": MODELS_CFG_DIR / "yolo11-p2-bifpn-ca.yaml",
        "has_p2": True,
        "expected_bifpn": 6,
        "expected_ca": 2,
    },
}


def auto_safe_batch_8gb(scale: str, has_p2: bool, imgsz: int) -> int:
    """
    Empirically calibrated batch size for 8 GB VRAM (RTX 5050 Laptop) so PyTorch
    never spills past 8 GB into slow Windows WDDM shared system RAM.
    Ultralytics `nbs=64` automatically adjusts gradient accumulation so effective batch=64.
    """
    if imgsz <= 640:
        table = {
            ("n", False): 16, ("n", True): 8,
            ("s", False): 16, ("s", True): 8,
            ("m", False): 8,  ("m", True): 4,
            ("l", False): 4,  ("l", True): 2,
            ("x", False): 2,  ("x", True): 2,
        }
    elif imgsz <= 960:
        table = {
            ("n", False): 8,  ("n", True): 4,
            ("s", False): 8,  ("s", True): 4,
            ("m", False): 4,  ("m", True): 2,
            ("l", False): 2,  ("l", True): 2,
            ("x", False): 2,  ("x", True): 1,
        }
    else:  # 1024 - 1280
        table = {
            ("n", False): 8,  ("n", True): 4,
            ("s", False): 4,  ("s", True): 2,
            ("m", False): 4,  ("m", True): 2,
            ("l", False): 2,  ("l", True): 1,
            ("x", False): 1,  ("x", True): 1,
        }
    return table.get((scale, has_p2), 2)


def materialize_scaled_yaml(template_path: Path | None, suffix: str, scale: str, out_dir: Path) -> str:
    """
    Create a scale-named YAML file (`yolo11{scale}-{suffix}.yaml`).
    IMPORTANT: Ultralytics `yaml_model_load` parses model scale from the `yolo11<scale>-`
    filename prefix and overwrites `cfg['scale']` if the filename lacks the scale letter!
    """
    if template_path is None:
        return f"yolo11{scale}.yaml"
    cfg = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    cfg["scale"] = scale
    cfg["nc"] = 4
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_suffix = suffix.replace("_", "-")
    out_yaml = out_dir / f"yolo11{scale}-{clean_suffix}.yaml"
    out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return str(out_yaml)


def build_stratified_subset_yaml(subset_size: int, seed: int, out_dir: Path) -> Path:
    """
    Build a deterministic group-stratified training subset YAML that:
      1. Retains 100% of rare `fcp` (2) and `fal` (3) training images.
      2. Samples whole source groups across the rest of `train` up to `subset_size`.
      3. Keeps `val` (all 4,338 images) and `test` unchanged!
    """
    train_img_dir = DATASET_DIR / "images" / "train"
    train_lbl_dir = DATASET_DIR / "labels" / "train"
    group_csv = DATASET_DIR / "group_assignments.csv"

    rare_imgs = []
    other_by_prefix = defaultdict(list)

    for entry in sorted(os.scandir(train_img_dir), key=lambda e: e.name):
        if not entry.is_file():
            continue
        stem = Path(entry.name).stem
        lbl_p = train_lbl_dir / f"{stem}.txt"
        has_rare = False
        if lbl_p.exists():
            for ln in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = ln.split()
                if parts and int(parts[0]) in (2, 3):
                    has_rare = True
                    break
        rel_path = (train_img_dir / entry.name).as_posix()
        if has_rare:
            rare_imgs.append(rel_path)
        else:
            base = entry.name.split(".rf.")[0]
            grp = re.sub(r"[-_]\d+(_jpg)?$", "", base)
            other_by_prefix[grp].append(rel_path)

    selected = list(rare_imgs)
    remaining_budget = max(0, subset_size - len(selected))

    rng = random.Random(seed)
    groups = list(other_by_prefix.items())
    rng.shuffle(groups)
    for _, paths in groups:
        if len(selected) >= subset_size:
            break
        if len(paths) <= remaining_budget:
            selected.extend(paths)
            remaining_budget -= len(paths)
        else:
            # Take deterministic prefix of last group to hit exact target count
            selected.extend(paths[:remaining_budget])
            remaining_budget = 0

    selected.sort()
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_list = out_dir / f"train_subset_{len(selected)}_seed{seed}.txt"
    txt_list.write_text("\n".join(selected) + "\n", encoding="utf-8")

    subset_yaml = out_dir / f"data_subset_{len(selected)}_seed{seed}.yaml"
    cfg = {
        "path": DATASET_DIR.as_posix(),
        "train": txt_list.as_posix(),
        "val": "images/val",
        "test": "images/test",
        "nc": 4,
        "names": {0: "vehicle", 1: "human", 2: "fcp", 3: "fal"},
    }
    subset_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(
        f"[Subset Ready] {len(selected)} train images ({len(rare_imgs)} rare fcp/fal retained 100%) -> {subset_yaml}",
        flush=True,
    )
    return subset_yaml


def verify_gpu() -> str:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is NOT available!")
    dev_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    arch_tag = f"sm_{cap[0]}{cap[1]}"
    print("=" * 76)
    print(f"GPU Detected   : {dev_name} ({vram_gb:.2f} GiB VRAM, {arch_tag})")
    print(f"PyTorch Build  : {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"Native {arch_tag} : {'YES' if arch_tag in torch.cuda.get_arch_list() else 'NO'}")
    print("=" * 76, flush=True)
    return "0"


def verify_model_layers(model: YOLO, exp_bifpn: int, exp_ca: int) -> dict:
    seq = model.model.model
    n_bifpn = sum(1 for m in seq if isinstance(m, BiFPN_Add))
    n_ca = sum(1 for m in seq if isinstance(m, CoordAttn))
    n_params = sum(p.numel() for p in model.model.parameters())
    if n_bifpn != exp_bifpn:
        raise RuntimeError(f"Expected {exp_bifpn} BiFPN_Add layers, got {n_bifpn}!")
    if n_ca != exp_ca:
        raise RuntimeError(f"Expected {exp_ca} CoordAttn layers, got {n_ca}!")
    print(f"  [Verified] params={n_params:,} | BiFPN_Add={n_bifpn} | CoordAttn={n_ca}", flush=True)
    return {"params": n_params, "bifpn_layers": n_bifpn, "ca_layers": n_ca}


def build_candidate_list(args, yaml_cache_dir: Path) -> list[dict]:
    cands = []
    if args.mode == "backbone":
        scales = [s.strip().lower() for s in args.scales.split(",") if s.strip()]
        neck = NECK_SPECS[args.neck]
        for sc in scales:
            yaml_path = materialize_scaled_yaml(neck["yaml_template"], neck["suffix"], sc, yaml_cache_dir)
            cands.append({
                "key": f"yolo11{sc}_{neck['suffix']}",
                "label": f"YOLO11{sc} — {neck['title']}",
                "scale": sc,
                "yaml": yaml_path,
                "pretrained": f"yolo11{sc}.pt",
                "has_p2": neck["has_p2"],
                "exp_bifpn": neck["expected_bifpn"],
                "exp_ca": neck["expected_ca"],
            })
    else:  # mode == "neck"
        sc = args.scale.strip().lower()
        for neck_key in ("stock", "p2", "bifpn", "bifpn_ca"):
            neck = NECK_SPECS[neck_key]
            yaml_path = materialize_scaled_yaml(neck["yaml_template"], neck["suffix"], sc, yaml_cache_dir)
            cands.append({
                "key": f"yolo11{sc}_{neck['suffix']}",
                "label": f"YOLO11{sc} — {neck['title']}",
                "scale": sc,
                "yaml": yaml_path,
                "pretrained": f"yolo11{sc}.pt",
                "has_p2": neck["has_p2"],
                "exp_bifpn": neck["expected_bifpn"],
                "exp_ca": neck["expected_ca"],
            })
    return cands


def evaluate_on_val(best_pt: Path, run_name: str, imgsz: int, rect: bool, batch: int, device: str, workers: int) -> dict:
    model = YOLO(str(best_pt))
    metrics = model.val(
        data=str(DATA_YAML),
        project=str(RESULTS_DIR),
        name=f"{run_name}_val",
        exist_ok=True,
        split="val",
        imgsz=imgsz,
        rect=rect,
        batch=batch,
        device=device,
        workers=workers,
        plots=True,
        verbose=False,
    )
    mp = float(metrics.box.mp)
    mr = float(metrics.box.mr)
    f1 = (2.0 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)

    ap50 = {c: 0.0 for c in SPEC_CLASSES}
    ap95 = {c: 0.0 for c in SPEC_CLASSES}
    for idx, cls_id in enumerate(metrics.box.ap_class_index):
        cname = model.names[int(cls_id)]
        ap50[cname] = float(metrics.box.ap50[idx])
        ap95[cname] = float(metrics.box.ap[idx])

    speed_ms = sum(float(v) for v in metrics.speed.values())
    infer_ms = float(metrics.speed.get("inference", 0.0))
    fps = (1000.0 / speed_ms) if speed_ms > 0 else 0.0

    return {
        "precision": mp,
        "recall": mr,
        "f1": f1,
        "map50": map50,
        "map50_95": map50_95,
        "vehicle_ap50": ap50["vehicle"],
        "human_ap50": ap50["human"],
        "fcp_ap50": ap50["fcp"],
        "fal_ap50": ap50["fal"],
        "vehicle_ap95": ap95["vehicle"],
        "human_ap95": ap95["human"],
        "fcp_ap95": ap95["fcp"],
        "fal_ap95": ap95["fal"],
        "infer_ms": infer_ms,
        "total_ms": speed_ms,
        "fps": fps,
    }


def write_summaries(rows: list[dict], out_csv: Path, out_md: Path, args, active_data_yaml: Path) -> None:
    if not rows:
        return
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # TEKNOFEST Mission 1 scores mAP@0.5 primarily; rank by mAP@0.5 then mAP@50:95
    ranked = sorted(rows, key=lambda r: (r["map50"], r["map50_95"]), reverse=True)
    winner = ranked[0]

    lines = [
        "# TEKNOFEST Spec Backbone & Neck Benchmark (`val` Split)",
        "",
        f"- **Dataset Config:** `{active_data_yaml}` (`0: vehicle, 1: human, 2: fcp, 3: fal` — `test` untouched)",
        f"- **Mode:** `{args.mode}` | `epochs={args.epochs}` | `train_imgsz={args.imgsz}` | `val_imgsz={args.val_imgsz or args.imgsz}` | `seed={args.seed}`",
        f"- **Leading Candidate (by Spec mAP@0.5):** **{winner['label']}** (`mAP@50={winner['map50']:.4f}`, `human AP50={winner['human_ap50']:.4f}`, `{winner['fps']:.1f} FPS`)",
        "",
        "## 1. Overall Detection & Runtime (`val` Split)",
        "",
        "| Model | Params | Batch | Train (min) | Precision | Recall | F1 | **mAP@50** | mAP@50:95 | Infer (ms) | FPS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ranked:
        lines.append(
            f"| **{r['label']}** | {r['params']:,} | {r['batch']} | {r['train_min']:.1f} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
            f"**{r['map50']:.4f}** | {r['map50_95']:.4f} | {r['infer_ms']:.2f} | {r['fps']:.1f} |"
        )

    lines += [
        "",
        "## 2. Per-Class Official Spec AP@50 (AP@50:95)",
        "",
        "| Model | `0: vehicle` | `1: human` | `2: fcp (UAP)` | `3: fal (UAI)` |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in ranked:
        lines.append(
            f"| **{r['label']}** | "
            f"{r['vehicle_ap50']:.4f} ({r['vehicle_ap95']:.4f}) | "
            f"**{r['human_ap50']:.4f}** ({r['human_ap95']:.4f}) | "
            f"{r['fcp_ap50']:.4f} ({r['fcp_ap95']:.4f}) | "
            f"{r['fal_ap50']:.4f} ({r['fal_ap95']:.4f}) |"
        )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="TEKNOFEST Spec Backbone & Neck Benchmark Runner")
    parser.add_argument("--mode", choices=["backbone", "neck"], default="backbone",
                        help="'backbone' compares scales (n,s,m) on one neck; 'neck' compares 4 necks at one scale.")
    parser.add_argument("--scales", type=str, default="n,s,m", help="Scales for --mode backbone (default: n,s,m)")
    parser.add_argument("--neck", choices=["stock", "p2", "bifpn", "bifpn_ca"], default="bifpn_ca",
                        help="Neck to use in --mode backbone (default: bifpn_ca)")
    parser.add_argument("--scale", type=str, default="s", help="Scale to use in --mode neck (default: s)")
    parser.add_argument("--epochs", type=int, default=25, help="Epochs per candidate (default: 25)")
    parser.add_argument("--imgsz", type=int, default=960, help="Training image size (default: 960)")
    parser.add_argument("--val-imgsz", type=int, default=0, help="Validation imgsz (0 = same as --imgsz; e.g. 1280 or 1920)")
    parser.add_argument("--val-rect", action="store_true", help="Use rectangular validation (recommended for 1920x1080)")
    parser.add_argument("--batch", type=int, default=0, help="Override batch size (0 = auto-safe for 8GB VRAM)")
    parser.add_argument("--data", type=str, default=str(DATA_YAML),
                        help="Path to dataset YAML (e.g., data.yaml or data_human_focus.yaml)")
    parser.add_argument("--subset-size", type=int, default=0,
                        help="Group-stratified train subset size retaining 100%% fcp/fal (0 = use --data as-is)")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers (default: 4)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--spec-augs", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable TEKNOFEST aerial/weather/scale augmentations (default: True)")
    parser.add_argument("--name-suffix", type=str, default="", help="Optional suffix for run folders & summary files")
    parser.add_argument("--only", type=str, default="", help="Comma-separated 1-based indices or keys to run")
    parser.add_argument("--force", action="store_true", help="Retrain even if weights/best.pt already exists")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build all candidates, transfer pretrained weights, test GPU forward/backward VRAM, and exit WITHOUT training.")
    args = parser.parse_args()

    base_data_yaml = Path(args.data)
    if not base_data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {base_data_yaml}")

    device = verify_gpu()
    setup_modules()

    work_dir = Path(tempfile.mkdtemp(prefix="yolo_bench_cfg_")) if args.dry_run else (RESULTS_DIR / "_configs")
    candidates = build_candidate_list(args, work_dir)

    if args.only.strip():
        tokens = {t.strip() for t in args.only.split(",") if t.strip()}
        candidates = [
            c for idx, c in enumerate(candidates, 1)
            if c["key"] in tokens or str(idx) in tokens
        ]
        if not candidates:
            raise ValueError(f"No candidates matched --only={args.only}")

    if args.dry_run:
        print(f"\n[DRY RUN] Verifying {len(candidates)} candidate(s) at imgsz={args.imgsz} (NO training will start)...")
        for idx, cand in enumerate(candidates, 1):
            bs = args.batch if args.batch > 0 else auto_safe_batch_8gb(cand["scale"], cand["has_p2"], args.imgsz)
            print(f"\n[{idx}/{len(candidates)}] {cand['label']} | batch={bs} (nbs=64) | pretrained={cand['pretrained']}")
            pt_file = ROOT_DIR / cand["pretrained"]
            model = YOLO(cand["yaml"])
            if pt_file.exists():
                model.load(str(pt_file))
            else:
                print(f"  (Note: {cand['pretrained']} will auto-download on first training run)")
            verify_model_layers(model, cand["exp_bifpn"], cand["exp_ca"])

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            net = model.model.cuda().train()
            x = torch.randn(bs, 3, args.imgsz, args.imgsz, device="cuda")
            with torch.amp.autocast("cuda"):
                out = net(x)
                loss = sum(t.float().mean() for t in (out["boxes"], out["scores"])) if isinstance(out, dict) else sum(t.float().mean() for t in out)
            loss.backward()
            net.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            alloc_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            res_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)
            print(f"  [GPU Pass OK] batch={bs} @ {args.imgsz}x{args.imgsz} -> allocated={alloc_gb:.2f} GiB, reserved={res_gb:.2f} GiB")
            del x, out, loss, net, model
            torch.cuda.empty_cache()
        print("\n[DRY RUN COMPLETE] All candidates verified cleanly. Ready whenever you want to start training!")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    active_data_yaml = (
        build_stratified_subset_yaml(args.subset_size, args.seed, work_dir)
        if args.subset_size > 0
        else base_data_yaml
    )

    out_csv = RESULTS_DIR / f"backbone_benchmark_summary{args.name_suffix}.csv"
    out_md = RESULTS_DIR / f"backbone_benchmark_summary{args.name_suffix}.md"
    val_imgsz = args.val_imgsz if args.val_imgsz > 0 else args.imgsz
    summary_rows = []

    for idx, cand in enumerate(candidates, 1):
        run_name = f"{idx}_{cand['key']}{args.name_suffix}"
        run_dir = RESULTS_DIR / run_name
        best_pt = run_dir / "weights" / "best.pt"
        bs = args.batch if args.batch > 0 else auto_safe_batch_8gb(cand["scale"], cand["has_p2"], args.imgsz)

        print(f"\n[{idx}/{len(candidates)}] === {cand['label']} ({run_name}) | batch={bs} ===", flush=True)
        model = YOLO(cand["yaml"]).load(cand["pretrained"])
        arch_info = verify_model_layers(model, cand["exp_bifpn"], cand["exp_ca"])

        if best_pt.exists() and not args.force:
            print(f"  Found existing {best_pt} — skipping training (--force to retrain).", flush=True)
            train_min = 0.0
            res_csv = run_dir / "results.csv"
            if res_csv.exists():
                with open(res_csv, "r", encoding="utf-8") as f:
                    last_r = list(csv.DictReader(f))[-1]
                    tk = next((k for k in last_r if k.strip() == "time"), None)
                    if tk:
                        train_min = float(last_r[tk]) / 60.0
        else:
            def _check_trainer(trainer, eb=cand["exp_bifpn"], ec=cand["exp_ca"]):
                seq = trainer.model.model
                nb = sum(1 for m in seq if isinstance(m, BiFPN_Add))
                nc_ = sum(1 for m in seq if isinstance(m, CoordAttn))
                print(f"  [Trainer Model Active] BiFPN_Add={nb} | CoordAttn={nc_}", flush=True)
                if nb != eb or nc_ != ec:
                    raise RuntimeError(f"Trainer layer mismatch: BiFPN_Add={nb} (exp {eb}), CoordAttn={nc_} (exp {ec})")

            model.add_callback("on_train_start", _check_trainer)
            train_kwargs = dict(
                data=str(active_data_yaml),
                project=str(RESULTS_DIR),
                name=run_name,
                exist_ok=True,
                pretrained=cand["pretrained"],
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=bs,
                workers=args.workers,
                device=device,
                seed=args.seed,
                deterministic=True,
                cos_lr=True,
                close_mosaic=min(10, max(0, args.epochs - 1)),
                amp=True,
                plots=True,
                save=True,
            )
            if args.spec_augs:
                train_kwargs.update(
                    mosaic=1.0,
                    scale=0.6,
                    degrees=10.0,
                    fliplr=0.5,
                    flipud=0.2,
                    hsv_s=0.7,
                    hsv_v=0.45,
                )
            t0 = time.time()
            model.train(**train_kwargs)
            train_min = (time.time() - t0) / 60.0

        val_stats = evaluate_on_val(
            best_pt=best_pt,
            run_name=run_name,
            imgsz=val_imgsz,
            rect=args.val_rect,
            batch=bs,
            device=device,
            workers=args.workers,
        )
        row = {
            "key": cand["key"],
            "label": cand["label"],
            "scale": cand["scale"],
            "batch": bs,
            "params": arch_info["params"],
            "bifpn_layers": arch_info["bifpn_layers"],
            "ca_layers": arch_info["ca_layers"],
            "train_min": round(train_min, 2),
            **val_stats,
        }
        summary_rows.append(row)
        write_summaries(summary_rows, out_csv, out_md, args, active_data_yaml)
        write_summaries(summary_rows, RESULTS_DIR / out_csv.name, RESULTS_DIR / out_md.name, args, active_data_yaml)
        print(
            f"  [Val] mAP50={val_stats['map50']:.4f} | human_AP50={val_stats['human_ap50']:.4f} | "
            f"vehicle_AP50={val_stats['vehicle_ap50']:.4f} | fcp={val_stats['fcp_ap50']:.4f} | "
            f"fal={val_stats['fal_ap50']:.4f} | FPS={val_stats['fps']:.1f}",
            flush=True,
        )
        torch.cuda.empty_cache()

    print(f"\nBenchmark finished! Results written to:\n  - {out_md}\n  - {out_csv}", flush=True)


if __name__ == "__main__":
    main()
