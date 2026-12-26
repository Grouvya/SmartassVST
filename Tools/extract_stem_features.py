#!/usr/bin/env python3
"""
Extract 18-D acoustic-temporal feature vectors from a folder of labeled audio stems
(WAV/FLAC) into a CSV compatible with Tools/train_role_classifier.py --features 18.

Directory layout expected:
  <stems_root>/<role_index_or_name>/*.wav
  where <role_index_or_name> is 0..12 or one of:
    sub808, kick, bass, vocal, snare, pluck, supersaw, hihat, pad, piano, guitar, strings, drumloop

Usage:
  pip install numpy soundfile
  python Tools/extract_stem_features.py --stems-dir ./labeled_stems --out features_18d.csv
  python Tools/train_role_classifier.py --dataset features_18d.csv --features 18 --out role_classifier.onnx
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import soundfile as sf

ROLE_MAP = {
    "sub808": 0, "sub": 0, "808": 0,
    "kick": 1,
    "bass": 2, "reese": 2,
    "vocal": 3, "vox": 3, "lead": 3,
    "snare": 4, "clap": 4,
    "pluck": 5, "arp": 5,
    "supersaw": 6, "chords": 6, "synth": 6,
    "hihat": 7, "hat": 7,
    "pad": 8, "fx": 8, "riser": 8,
    "piano": 9, "keys": 9,
    "guitar": 10, "gtr": 10,
    "strings": 11, "brass": 11,
    "drumloop": 12, "drums": 12,
}

BAND_EDGES_HZ = [20, 60, 150, 400, 1000, 2500, 6000, 12000, 20000]


def resolve_role_label(folder_name: str):
    if folder_name.isdigit():
        idx = int(folder_name)
        return idx if 0 <= idx < 13 else None
    key = folder_name.strip().lower()
    return ROLE_MAP.get(key)


def extract_18d_from_audio(audio: np.ndarray, sr: int):
    if audio.ndim == 1:
        left = right = audio.astype(np.float64)
    else:
        left = audio[:, 0].astype(np.float64)
        right = audio[:, 1].astype(np.float64)

    n = min(len(left), sr * 30)
    if n < 2048:
        return None
    left, right = left[:n], right[:n]
    mono = 0.5 * (left + right)
    rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    if rms < 1e-4:
        return None

    win = np.hanning(2048)
    hop = 1024
    band_accum = np.zeros(8, dtype=np.float64)
    centroid_accum = 0.0
    flatness_accum = 0.0
    frames = 0
    freqs = np.fft.rfftfreq(2048, d=1.0 / sr)

    for start in range(0, n - 2048, hop):
        seg = mono[start:start + 2048] * win
        mag = np.abs(np.fft.rfft(seg)) + 1e-12
        pow_spec = mag * mag
        tot_pow = float(np.sum(pow_spec))
        if tot_pow < 1e-10:
            continue
        for b in range(8):
            mask = (freqs >= BAND_EDGES_HZ[b]) & (freqs < BAND_EDGES_HZ[b + 1])
            band_accum[b] += float(np.sum(pow_spec[mask]))
        centroid_hz = float(np.sum(freqs * pow_spec) / tot_pow)
        centroid_accum += min(1.0, max(0.0, math.log2(max(20.0, centroid_hz) / 20.0) / 10.0))
        geo_mean = float(np.exp(np.mean(np.log(mag))))
        arith_mean = float(np.mean(mag))
        flatness_accum += min(1.0, max(0.0, geo_mean / (arith_mean + 1e-12)))
        frames += 1

    if frames == 0:
        return None
    band_norm = band_accum / (np.sum(band_accum) + 1e-12)
    centroid_norm = centroid_accum / frames
    flatness = flatness_accum / frames

    peak = float(np.max(np.abs(mono)))
    crest_db = 20.0 * math.log10(max(1.0, peak / rms))
    transient_ratio = min(1.0, max(0.0, (crest_db - 4.0) / 18.0))

    denom = math.sqrt(float(np.sum(left * left) * np.sum(right * right)) + 1e-12)
    corr = max(-1.0, min(1.0, float(np.sum(left * right) / denom)))
    stereo_width = min(1.0, max(0.0, 1.0 - max(0.0, corr)))

    low_e = float(band_norm[1] + band_norm[2]) + 1e-6
    hi_e = float(band_norm[5] + band_norm[6] + band_norm[7]) + 1e-6
    tilt_db = 10.0 * math.log10(hi_e / low_e)
    tilt_norm = min(1.0, max(0.0, (tilt_db + 18.0) / 36.0))
    plr_norm = min(1.0, max(0.0, crest_db / 24.0))
    pitch_norm = 0.0
    low_width = stereo_width * 0.25
    high_width = min(1.0, stereo_width * 1.15)
    res_norm = 0.25

    return list(band_norm) + [
        centroid_norm, flatness, transient_ratio, stereo_width,
        tilt_norm, plr_norm, pitch_norm, low_width, high_width, res_norm
    ]


def main():
    parser = argparse.ArgumentParser(description="Extract 18-D features from labeled audio stems")
    parser.add_argument("--stems-dir", required=True, type=Path, help="Root folder with role subfolders")
    parser.add_argument("--out", default=Path("features_18d.csv"), type=Path, help="Output CSV path")
    args = parser.parse_args()

    rows = []
    for sub in sorted(args.stems_dir.iterdir()):
        if not sub.is_dir():
            continue
        label = resolve_role_label(sub.name)
        if label is None:
            continue
        for audio_file in sorted(sub.glob("*")):
            if audio_file.suffix.lower() not in {".wav", ".flac", ".aiff", ".aif"}:
                continue
            data, sr = sf.read(str(audio_file), always_2d=True)
            feats = extract_18d_from_audio(data, sr)
            if feats is not None:
                rows.append([f"{v:.6f}" for v in feats] + [str(label)])

    if not rows:
        raise SystemExit(f"No valid labeled stems found under {args.stems_dir}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    print(f"Wrote {len(rows)} 18-D feature rows to {args.out}")


if __name__ == "__main__":
    main()
