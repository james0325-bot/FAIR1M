#!/usr/bin/env python3
"""Draw a trained model's predictions on sample validation images.

    .venv/bin/python scripts/predict_samples.py <weights.pt> <out_name> [n_images] [--src DIR]

Picks n images (default 20) spread evenly over --src (default: the converted val set,
datasets/processed/fair1m5/images/val), in a fixed order so reruns pick the same ones,
and saves annotated JPGs to runs/predict/<out_name>/.

Predictions are labelled with the model's own class names, so this also works for models
whose class order differs from configs/fair1m5.yaml (e.g. the YOLO11 weights trained on Windows).
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("out_name")
ap.add_argument("n", nargs="?", type=int, default=20)
ap.add_argument("--src", default=str(ROOT / "datasets" / "processed" / "fair1m5" / "images" / "val"))
ap.add_argument("--imgsz", type=int, default=1024)
ap.add_argument("--conf", type=float, default=0.25)
a = ap.parse_args()

imgs = sorted(p for p in Path(a.src).iterdir() if p.suffix.lower() in EXTS)
if not imgs:
    raise SystemExit(f"no images in {a.src}")
step = max(len(imgs) // a.n, 1)
picks = [str(p) for p in imgs[::step][:a.n]]

device = 0 if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = YOLO(a.weights)
model.predict(picks, imgsz=a.imgsz, conf=a.conf, max_det=1000, save=True, line_width=2, device=device,
              project=str(ROOT / "runs" / "predict"), name=a.out_name, exist_ok=True, verbose=False)
print(f"saved {len(picks)} images -> runs/predict/{a.out_name}")
