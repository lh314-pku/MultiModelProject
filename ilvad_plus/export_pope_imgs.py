#!/usr/bin/env python3
"""Export any missing POPE images from local parquet files into official/data/coco/val2014."""
import glob
import io
import os
from PIL import Image
import pyarrow.parquet as pq

VAL_DIR = "/home/liruixiang/ilvad/official/data/coco/val2014"
PARQ_DIR = "/data/liruixiang/ilvad_repro/data/pope"
os.makedirs(VAL_DIR, exist_ok=True)

existing = set(os.listdir(VAL_DIR))
print(f"Existing val2014 images: {len(existing)}", flush=True)
exported = 0
for pf in sorted(glob.glob(os.path.join(PARQ_DIR, "*.parquet"))):
    tbl = pq.read_table(pf, columns=["image_source", "image"])
    srcs = tbl["image_source"].to_pylist()
    imgs = tbl["image"].to_pylist()
    for src, img_dict in zip(srcs, imgs):
        fname = src if src.endswith(".jpg") else f"{src}.jpg"
        if fname in existing:
            continue
        raw = img_dict["bytes"] if isinstance(img_dict, dict) else img_dict
        with open(os.path.join(VAL_DIR, fname), "wb") as f:
            f.write(raw)
        existing.add(fname)
        exported += 1
print(f"Exported {exported} new POPE images -> total val2014 images: {len(existing)}", flush=True)
