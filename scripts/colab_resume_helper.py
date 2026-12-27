"""
Lightweight checkpoint synchronization & Colab resume helper for Mission 1 training.

Allows seamless `last.pt` checkpoint preservation across Google Colab disconnects
or local RTX 5050 <-> Colab handoffs via a synced directory (e.g., Google Drive).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import torch


def inspect_checkpoint_status(ckpt_path: Path) -> dict[str, Any]:
    """Inspect an Ultralytics `.pt` checkpoint to determine if training is incomplete."""
    if not ckpt_path.is_file():
        return {"exists": False, "resumable": False, "finished": False, "epoch": None}
    try:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    except Exception:
        return {"exists": True, "resumable": False, "finished": False, "epoch": None}

    epoch = ckpt.get("epoch", -1)
    has_opt = ckpt.get("optimizer") is not None
    train_args = ckpt.get("train_args") or {}
    total_epochs = train_args.get("epochs")
    finished = (epoch == -1) or (not has_opt)
    return {
        "exists": True,
        "resumable": bool(not finished),
        "finished": bool(finished),
        "epoch": epoch,
        "total_epochs": total_epochs,
    }


def pull_newer_checkpoint(sync_dir: Path | None, local_weights_dir: Path, run_tag: str) -> None:
    """Copy `<sync_dir>/<run_tag>_last.pt` / `_best.pt` / `_best_map50.pt` into `local_weights_dir` if newer."""
    if sync_dir is None or not sync_dir.exists():
        return
    local_weights_dir.mkdir(parents=True, exist_ok=True)
    for kind in ("last", "best", "best_map50"):
        remote = sync_dir / f"{run_tag}_{kind}.pt"
        local = local_weights_dir / f"{kind}.pt"
        if remote.is_file():
            if (not local.is_file()) or (remote.stat().st_mtime > local.stat().st_mtime):
                shutil.copy2(remote, local)
                print(f"[Sync Pull] Copied newer {remote} -> {local}", flush=True)


def push_checkpoints(local_weights_dir: Path, sync_dir: Path | None, run_tag: str) -> None:
    """Push `last.pt`, `best.pt`, and `best_map50.pt` atomically to `<sync_dir>/<run_tag>_*.pt`."""
    if sync_dir is None:
        return
    sync_dir.mkdir(parents=True, exist_ok=True)
    for kind in ("last", "best", "best_map50"):
        local = local_weights_dir / f"{kind}.pt"
        if local.is_file():
            tmp = sync_dir / f".{run_tag}_{kind}.pt.tmp"
            dst = sync_dir / f"{run_tag}_{kind}.pt"
            shutil.copy2(local, tmp)
            tmp.replace(dst)
