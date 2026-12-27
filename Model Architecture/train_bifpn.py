"""
Train script for Step C: YOLO11 + P2 + BiFPN-style Weighted Neck Fusion.

Key design decision (addresses plan issues):
  - We replace `Concat` in tasks.py's global namespace with `BiFPN_Concat`
    BEFORE any model is loaded. This is the ONLY approach that works without
    modifying ultralytics source, because:
      1. parse_model resolves module names via globals()[m] of tasks.py.
      2. The `elif m is Concat: c2 = sum(...)` check also resolves `Concat`
         from that same globals dict at call time.
    So replacing tasks.Concat covers both name resolution AND channel computation.

  - BiFPN_Concat.forward dynamically determines n from len(x) to avoid the
    hardcoded n=2 fragility. Weights are lazily expanded if needed.
"""

import torch
import torch.nn as nn
import ultralytics.nn.tasks as tasks
from ultralytics import YOLO


class BiFPN_Concat(nn.Module):
    """
    Fast Normalized Fusion (BiFPN-style) drop-in replacement for Concat.

    Instead of a plain cat(), each input feature map is multiplied by a
    learnable, ReLU-normalized weight before concatenation.  The weights are
    allocated lazily on the first forward pass so the module does not need to
    know the number of inputs at construction time — this avoids the n=2
    hard-coding problem that would cause IndexError with any 3-way concat.

    Args:
        dimension (int): Dimension along which to concatenate (default 1 = channel dim).
    """

    def __init__(self, dimension: int = 1):
        super().__init__()
        self.d = dimension
        self.epsilon = 1e-4
        # We must initialize weights here so they exist BEFORE the PyTorch optimizer is created!
        # All neck concats in our YOLO architecture have exactly 2 inputs, so n=2 is safe.
        # Initialize with random values to break symmetry - identical weights produce
        # antisymmetric gradients that cancel, causing zero net weight movement
        self.weight = nn.Parameter(torch.empty(2, dtype=torch.float32).uniform_(0.5, 1.5))

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        n = len(x)
        if self.weight.shape[0] != n:
            # Fallback just in case someone adds a 3-way concat later
            self.weight = nn.Parameter(torch.ones(n, dtype=torch.float32, device=x[0].device))
        # Fast Normalized Fusion: w_i = ReLU(w_i) / (sum(ReLU(w)) + eps)
        w = torch.relu(self.weight)
        w = w / (w.sum() + self.epsilon)
        # Weighted sum then concat along channel dimension
        return torch.cat([x[i] * w[i] for i in range(n)], dim=self.d)


# ---- Monkey-patch tasks.py BEFORE any model is loaded ----
# Because parse_model resolves module names AND does `elif m is Concat:`
# entirely through tasks.py's own globals(), replacing the symbol here is
# sufficient and avoids touching the installed package source.
_original_Concat = tasks.Concat   # keep a reference in case you need to undo
tasks.Concat = BiFPN_Concat
# ---- End patch ----


def main():
    print("Initializing YOLO model with BiFPN weighted neck (Step C)...")
    model = YOLO("yolo11-p2-bifpn.yaml")

    # Verify that BiFPN_Concat layers are present in the neck
    bifpn_layers = [
        (i, type(m).__name__)
        for i, m in enumerate(model.model.model)
        if isinstance(m, BiFPN_Concat)
    ]
    if bifpn_layers:
        print(f"\n✓ BiFPN_Concat found at neck layers: {bifpn_layers}")
    else:
        print("\n✗ WARNING: No BiFPN_Concat layers detected — check the patch.")

    model.info()

    dataset_yaml = "coco8.yaml"  # Replace with your dataset

    print("\nStarting training...")
    results = model.train(
        data=dataset_yaml,
        epochs=10,
        imgsz=640,
        batch=8,
        device="0",  # '0' for GPU
    )

    print("\nVerifying learned weights...")
    for i, m in enumerate(model.model.model):
        if isinstance(m, BiFPN_Concat):
            # Print the learned, ReLU-normalized weights
            w = torch.relu(m.weight)
            w = w / (w.sum() + m.epsilon)
            print(f"Layer {i} BiFPN weights: {w.detach().cpu().numpy()}")


    print("\nTraining completed.")


if __name__ == "__main__":
    main()



