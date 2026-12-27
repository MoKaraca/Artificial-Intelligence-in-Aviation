"""
Train script for Step D: YOLO11 + P2 + BiFPN Weighted Neck + Coordinate Attention (P2 & P3).

Usage:
    py train_bifpn_ca.py

Architecture additions vs Step C:
  - CoordAttn inserted after P2 fused C3k2 output (32 channels, r=16)
  - CoordAttn inserted after P3 fused C3k2 output (64 channels, r=16)
  - Spec rationale: small objects benefit most from positional/contextual
    re-weighting at high resolution (P2=stride4, P3=stride8).

CoordAttn (Hou et al., CVPR 2021):
  Factorizes channel attention into two 1D encodings (horizontal + vertical),
  capturing long-range dependencies while preserving precise positional info.
  Unlike SE/CBAM which collapse spatial dims, CA encodes WHERE features are,
  not just WHAT -- directly useful for nadir small-object detection where
  ground-plane position correlates with object class/heading/context.

Injection strategy (same as BiFPN_Concat):
  tasks.CoordAttn = CoordAttn before YOLO() is called so parse_model can
  resolve the name from tasks.py globals() without modifying any source.
  parse_model sees the YAML arg list [inp_channels, r] and passes them
  to CoordAttn.__init__(inp_channels, r).
"""

import torch
import torch.nn as nn
import ultralytics.nn.tasks as tasks
from ultralytics import YOLO


# ============================================================
# BiFPN_Concat (carried forward from Step C -- unchanged)
# ============================================================
class BiFPN_Concat(nn.Module):
    """
    Fast Normalized Fusion (BiFPN-style) drop-in replacement for Concat.
    Learnable per-input weights (ReLU-normalized) before concatenation.
    Initialized with uniform_(0.5, 1.5) to break symmetry.
    """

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


# ============================================================
# CoordAttn (Hou et al., CVPR 2021 -- adapted for YOLO neck)
# ============================================================
class CoordAttn(nn.Module):
    """
    Coordinate Attention block (Hou et al., CVPR 2021).

    Factorizes spatial attention into horizontal and vertical 1D encodings,
    preserving positional information discarded by standard global pooling.

    Args:
        inp (int): Input channel count (must match feature map channels).
        r   (int): Reduction ratio for the bottleneck (default 16).
                   Bottleneck channels = max(8, inp // r) to avoid collapse.

    Input/Output: (B, C, H, W) -> (B, C, H, W)  [shape-preserving]
    """

    def __init__(self, inp: int, r: int = 16):
        super().__init__()
        mid = max(8, inp // r)

        # Shared 1x1 conv that encodes the concatenated H+W strip
        self.conv_encode = nn.Sequential(
            nn.Conv2d(inp, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
        )

        # Two separate 1x1 convs to produce H-direction and W-direction gates
        self.conv_h = nn.Conv2d(mid, inp, kernel_size=1, bias=False)
        self.conv_w = nn.Conv2d(mid, inp, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # 1. Pool along each spatial axis to produce 1D positional strips
        pool_h = nn.functional.adaptive_avg_pool2d(x, (H, 1))  # (B, C, H, 1)
        pool_w = nn.functional.adaptive_avg_pool2d(x, (1, W))  # (B, C, 1, W)
        pool_w = pool_w.permute(0, 1, 3, 2)                    # (B, C, W, 1)

        # 2. Concatenate along the spatial dim and encode jointly
        combined = torch.cat([pool_h, pool_w], dim=2)          # (B, C, H+W, 1)
        encoded = self.conv_encode(combined)                    # (B, mid, H+W, 1)

        # 3. Split back and produce per-axis attention gates
        enc_h, enc_w = encoded.split([H, W], dim=2)
        attn_h = torch.sigmoid(self.conv_h(enc_h))             # (B, C, H, 1)
        attn_w = torch.sigmoid(self.conv_w(enc_w.permute(0, 1, 3, 2)))  # (B, C, 1, W)

        # 4. Recalibrate: broadcast-multiply original feature map
        return x * attn_h * attn_w


# ============================================================
# Monkey-patch tasks.py BEFORE any model is loaded
# ============================================================
_original_Concat = tasks.Concat
tasks.Concat = BiFPN_Concat      # Step C: replace all neck Concat with weighted fusion
tasks.CoordAttn = CoordAttn      # Step D: register CoordAttn for parse_model resolution
# ============================================================


def main():
    print("Initializing YOLO model with BiFPN + Coordinate Attention neck (Step D)...")
   #model = YOLO("yolo11-p2-bifpn-ca.yaml")
    model = YOLO(r"%USERPROFILE%\OneDrive\Desktop\Havacalikta Yapay Zeka\Model Architecture\runs\detect\train-11\weights\last.pt")

    # ---- Verification: BiFPN_Concat layers ----
    bifpn_layers = [
        (i, type(m).__name__)
        for i, m in enumerate(model.model.model)
        if isinstance(m, BiFPN_Concat)
    ]
    if bifpn_layers:
        print(f"\n✓ BiFPN_Concat found at neck layers: {bifpn_layers}")
    else:
        print("\n✗ WARNING: No BiFPN_Concat layers detected - check the patch.")

    # ---- Verification: CoordAttn layers ----
    ca_layers = [
        (i, type(m).__name__)
        for i, m in enumerate(model.model.model)
        if isinstance(m, CoordAttn)
    ]
    if ca_layers:
        print(f"✓ CoordAttn found at neck layers:   {ca_layers}")
    else:
        print("✗ WARNING: No CoordAttn layers detected - check the patch.")

    model.info()

    dataset_yaml = r"%USERPROFILE%\OneDrive\Desktop\Havacalikta Yapay Zeka\datasets\data_teknofest.yaml"  # dataset path

    print("\nStarting training...")
    results = model.train(
        #resume=True,
        data=dataset_yaml,
        epochs=88,
        imgsz=1088,
        batch=2,
        device="0",  # CPU: "cpu"
    )

    print("\nVerifying learned BiFPN weights...")
    for i, m in enumerate(model.model.model):
        if isinstance(m, BiFPN_Concat):
            w = torch.relu(m.weight)
            w = w / (w.sum() + m.epsilon)
            print(f"  Layer {i:2d} BiFPN weights: {w.detach().cpu().numpy()}")

    print("\nCoordAttn parameter counts:")
    for i, m in enumerate(model.model.model):
        if isinstance(m, CoordAttn):
            n_params = sum(p.numel() for p in m.parameters())
            print(f"  Layer {i:2d} CoordAttn: {n_params} params")

    print("\nTraining completed.")


if __name__ == "__main__":
    main()


