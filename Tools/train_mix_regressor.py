#!/usr/bin/env python3
"""
Train and export a lightweight ONNX multi-track gain/pan/EQ regressor compatible with
Source/AI/OnnxMixRegressor.h (input: float32 [1, 36], output: float32 [1, 8]).

Usage:
  pip install torch onnx
  python Tools/train_mix_regressor.py --bootstrap-synthetic --out mix_regressor.onnx
"""

import argparse
import csv
import random
from pathlib import Path

import torch
import torch.nn as nn


class MixRegressorMLP(nn.Module):
    def __init__(self, in_dim: int = 36, hidden: int = 64, out_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_synthetic_dataset(samples: int = 4000):
    rng = random.Random(77)
    xs, ys = [], []
    for _ in range(samples):
        # Normalized 8-band spectral profiles for track (t) and mix context (m)
        t_bands = [rng.random() ** 1.4 for _ in range(8)]
        s_t = sum(t_bands) + 1e-6
        t_bands = [v / s_t for v in t_bands]
        m_bands = [rng.random() ** 1.3 for _ in range(8)]
        s_m = sum(m_bands) + 1e-6
        m_bands = [v / s_m for v in m_bands]

        t = t_bands + [rng.random() for _ in range(10)]
        m = m_bands + [rng.random() for _ in range(10)]

        # Psychoacoustic targets:
        # - Gain: lift vocal/lead presence when masked, tame mud clash, protect high-crest transients (t[13])
        presence_adv = (t[4] + t[5]) - (m[4] + m[5])
        mud_clash = t[2] * m[2]
        crest_lift = 0.6 * max(0.0, t[13] - 0.5)
        gain_delta = max(-3.5, min(3.5, 1.8 * presence_adv - 1.8 * mud_clash + crest_lift))

        # - Pan: keep low-end & wide stereo beds (t[16]) near center; pan narrow mid/high layers wider
        low_anchor = min(1.0, t[0] + t[1])
        bed_guard = 1.0 - 0.55 * t[16]
        pan_delta = max(-0.28, min(0.28, (t[11] - 0.35) * 0.45 * (1.0 - low_anchor) * bed_guard))

        # - 6-band EQ: sub/mud carve on clash, clarity lift, harshness/resonance taming (t[17]), tilt balance (t[12])
        res_tame = 1.6 * max(0.0, t[17] - 0.35)
        tilt_air = 0.9 * (0.5 - t[12])
        eq = [
            max(-3.5, min(3.5, -2.2 * t[0] * m[0])),
            max(-3.5, min(3.5, -2.4 * t[2] * m[2] - 0.8 * t[1] * m[1])),
            max(-3.5, min(3.5, 1.4 * (t[3] - m[3]) - 0.7 * mud_clash)),
            max(-3.5, min(3.5, 1.6 * (t[4] - m[4]) - 0.5 * res_tame)),
            max(-3.5, min(3.5, 1.3 * (t[5] - m[5]) - res_tame)),
            max(-3.5, min(3.5, 0.9 * (t[6] - m[6]) + tilt_air - 0.4 * res_tame)),
        ]
        xs.append(t + m)
        ys.append([gain_delta, pan_delta] + eq)
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32)


def load_csv(path: Path):
    xs, ys = [], []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < 44:
                continue
            try:
                vals = [float(v) for v in row[:44]]
            except ValueError:
                continue
            xs.append(vals[:36])
            ys.append(vals[36:44])
    if not xs:
        raise SystemExit(f"No valid 36+8 regressor rows found in {path}")
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser(description="Train & export Smartass VST ONNX mix regressor")
    parser.add_argument("--dataset", type=Path, help="CSV with 36 input features + 8 target deltas")
    parser.add_argument("--bootstrap-synthetic", action="store_true", help="Generate synthetic training data")
    parser.add_argument("--out", default=Path("mix_regressor.onnx"), type=Path, help="Output ONNX file path")
    parser.add_argument("--epochs", default=80, type=int, help="Training epochs")
    args = parser.parse_args()

    if args.bootstrap_synthetic:
        x, y = build_synthetic_dataset()
    elif args.dataset is not None:
        x, y = load_csv(args.dataset)
    else:
        raise SystemExit("Provide either --dataset <file.csv> or --bootstrap-synthetic")

    model = MixRegressorMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(1, args.epochs + 1):
        opt.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
        if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:3d}/{args.epochs} | mse={loss.item():.5f}")

    model.eval()
    dummy = torch.zeros(1, 36, dtype=torch.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(args.out),
        input_names=["track_and_context"],
        output_names=["mix_deltas"],
        opset_version=17,
        dynamic_axes={"track_and_context": {0: "batch"}, "mix_deltas": {0: "batch"}},
        dynamo=False,
    )
    print(f"Exported ONNX mix regressor to: {args.out}")
    print("Install to Documents/SmartassVST/Models/mix_regressor.onnx.")


if __name__ == "__main__":
    main()
