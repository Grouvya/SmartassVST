#!/usr/bin/env python3
"""
Train and export a lightweight ONNX role classifier compatible with
Source/AI/OnnxRoleClassifier.h (input: float32 [1, 12], output: float32 [1, 13]).

Usage:
  pip install torch onnx
  python Tools/train_role_classifier.py --dataset features.csv --out role_classifier.onnx

Expected CSV format (no header or with header):
  f0,f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,label_index
  where f0..f11 match InstrumentClassifier::extractFeatureVector() and label_index is 0..12.
"""

import argparse
import csv
import random
from pathlib import Path

import torch
import torch.nn as nn


# 12-D canonical prototypes matching InstrumentClassifier::prototypes (0..12)
BASE_PROTOTYPES_12 = [
    [0.58, 0.30, 0.07, 0.03, 0.01, 0.01, 0.00, 0.00, 0.10, 0.08, 0.14, 0.04],  # 0: Sub808
    [0.44, 0.34, 0.10, 0.04, 0.03, 0.03, 0.01, 0.01, 0.16, 0.25, 0.88, 0.04],  # 1: Kick
    [0.26, 0.34, 0.20, 0.10, 0.06, 0.03, 0.01, 0.00, 0.26, 0.22, 0.28, 0.48],  # 2: BassReese
    [0.01, 0.04, 0.16, 0.30, 0.28, 0.15, 0.05, 0.01, 0.50, 0.14, 0.24, 0.12],  # 3: VocalLead
    [0.02, 0.10, 0.18, 0.14, 0.16, 0.20, 0.14, 0.06, 0.54, 0.68, 0.90, 0.22],  # 4: SnareClap
    [0.01, 0.06, 0.18, 0.26, 0.24, 0.15, 0.07, 0.03, 0.52, 0.24, 0.72, 0.36],  # 5: PluckArp
    [0.02, 0.08, 0.18, 0.22, 0.20, 0.15, 0.10, 0.05, 0.56, 0.34, 0.26, 0.72],  # 6: SupersawChords
    [0.00, 0.00, 0.02, 0.04, 0.08, 0.22, 0.36, 0.28, 0.85, 0.80, 0.78, 0.24],  # 7: HiHatPerc
    [0.03, 0.10, 0.18, 0.20, 0.18, 0.14, 0.10, 0.07, 0.52, 0.38, 0.08, 0.90],  # 8: PadFXRiser
    [0.03, 0.14, 0.26, 0.26, 0.16, 0.09, 0.04, 0.02, 0.38, 0.10, 0.52, 0.34],  # 9: PianoKeys
    [0.01, 0.08, 0.22, 0.24, 0.22, 0.14, 0.06, 0.03, 0.48, 0.30, 0.58, 0.26],  # 10: Guitar
    [0.02, 0.10, 0.20, 0.26, 0.20, 0.12, 0.07, 0.03, 0.44, 0.14, 0.12, 0.62],  # 11: StringsBrass
    [0.18, 0.18, 0.14, 0.10, 0.10, 0.12, 0.11, 0.07, 0.48, 0.55, 0.76, 0.22],  # 12: DrumLoop
]

# Extra 6 dims: tiltNorm, plrNorm, pitchNorm, lowWidth, highWidth, resNorm
EXTRA_6_PRIORS = [
    [0.15, 0.25, 0.10, 0.02, 0.05, 0.10],  # Sub808
    [0.20, 0.68, 0.14, 0.02, 0.08, 0.15],  # Kick
    [0.28, 0.28, 0.22, 0.12, 0.45, 0.20],  # BassReese
    [0.52, 0.45, 0.55, 0.05, 0.22, 0.30],  # VocalLead
    [0.62, 0.72, 0.40, 0.08, 0.28, 0.35],  # SnareClap
    [0.55, 0.62, 0.62, 0.10, 0.40, 0.22],  # PluckArp
    [0.56, 0.26, 0.58, 0.15, 0.75, 0.38],  # SupersawChords
    [0.82, 0.58, 0.00, 0.05, 0.32, 0.40],  # HiHatPerc
    [0.48, 0.22, 0.45, 0.30, 0.85, 0.20],  # PadFXRiser
    [0.44, 0.52, 0.52, 0.10, 0.35, 0.18],  # PianoKeys
    [0.50, 0.54, 0.48, 0.08, 0.30, 0.25],  # Guitar
    [0.46, 0.34, 0.56, 0.18, 0.60, 0.22],  # StringsBrass
    [0.50, 0.64, 0.20, 0.06, 0.28, 0.25],  # DrumLoop
]


def build_bootstrap_dataset(feature_dim: int, samples_per_class: int = 200):
    rng = random.Random(42)
    xs, ys = [], []
    for c in range(13):
        base = BASE_PROTOTYPES_12[c] + (EXTRA_6_PRIORS[c] if feature_dim == 18 else [])
        for _ in range(samples_per_class):
            row = [min(1.0, max(0.0, v + rng.gauss(0.0, 0.045))) for v in base]
            xs.append(row)
            ys.append(c)
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


class RoleMLP(nn.Module):
    def __init__(self, in_dim: int = 12, hidden: int = 64, num_classes: int = 13):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_csv(path: Path, feature_dim: int):
    xs, ys = [], []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < feature_dim + 1:
                continue
            try:
                feats = [float(v) for v in row[:feature_dim]]
                label = int(row[feature_dim])
            except ValueError:
                continue
            if 0 <= label < 13:
                xs.append(feats)
                ys.append(label)
    if not xs:
        raise SystemExit(f"No valid {feature_dim}-feature + label rows found in {path}")
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(description="Train & export Smartass VST ONNX role classifier")
    parser.add_argument("--dataset", type=Path, help="CSV with features + integer role label (0..12)")
    parser.add_argument("--bootstrap-prototypes", action="store_true",
                        help="Generate synthetic training data from canonical 13 role prototypes")
    parser.add_argument("--features", default=18, choices=[12, 18], type=int, help="Feature count (12=legacy, 18=extended)")
    parser.add_argument("--out", default=Path("role_classifier.onnx"), type=Path, help="Output ONNX file path")
    parser.add_argument("--epochs", default=120, type=int, help="Training epochs")
    parser.add_argument("--lr", default=3e-3, type=float, help="Learning rate")
    args = parser.parse_args()

    if args.bootstrap_prototypes:
        x, y = build_bootstrap_dataset(args.features)
    elif args.dataset is not None:
        x, y = load_csv(args.dataset, args.features)
    else:
        raise SystemExit("Provide either --dataset <file.csv> or --bootstrap-prototypes")
    model = RoleMLP(in_dim=args.features)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(1, args.epochs + 1):
        opt.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()
        if epoch == 1 or epoch % 30 == 0 or epoch == args.epochs:
            acc = (logits.argmax(dim=1) == y).float().mean().item() * 100.0
            print(f"Epoch {epoch:3d}/{args.epochs} | loss={loss.item():.4f} | train_acc={acc:.1f}%")

    model.eval()
    dummy = torch.zeros(1, args.features, dtype=torch.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(args.out),
        input_names=["features"],
        output_names=["role_logits"],
        opset_version=17,
        dynamic_axes={"features": {0: "batch"}, "role_logits": {0: "batch"}},
        dynamo=False,
    )
    print(f"Exported ONNX role classifier to: {args.out}")
    print("Install to Documents/SmartassVST/Models/role_classifier.onnx and build with -DSMARTASS_ONNXRUNTIME_PATH=<sdk>.")


if __name__ == "__main__":
    main()
