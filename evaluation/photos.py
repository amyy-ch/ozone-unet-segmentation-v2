"""Helpers for working with whole photographs rebuilt from their 512 x 512 patches.

Before tiling, each photograph was zero-padded on the bottom and right to the next multiple of 512 pixels, and tiles
were placed every 384 pixels with the last row and column aligned to the padded edge. Stitching reverses this: tiles go
back to their (row, col) positions, overlaps are averaged, and the padding is cropped off.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

# Native photograph sizes in the dataset (either orientation).
SIZES = [(4032, 3024), (3072, 2304), (6000, 4000), (5184, 3456)]


def native_size(padded_h, padded_w):
    """Return the photograph's native (height, width) from its padded size."""
    for a, b in SIZES:
        for h, w in ((a, b), (b, a)):
            if padded_h - 512 < h <= padded_h and padded_w - 512 < w <= padded_w:
                return h, w
    raise ValueError(f"unknown photograph size for padded {padded_h} x {padded_w}")


def photos_in_split(data, split):
    """{photo stem: [metadata entries]} for one split, from patch_metadata.json."""
    out = defaultdict(list)
    for e in json.load(open(Path(data) / "patch_metadata.json")):
        if e["split"] == split:
            out[e["stem"]].append(e)
    return dict(sorted(out.items()))


def padded_size(entries):
    return max(e["row"] for e in entries) + 512, max(e["col"] for e in entries) + 512


def pack(mask):
    return np.packbits(mask, axis=-1)


def unpack(bits, width):
    return np.unpackbits(bits, axis=-1)[:, :width].astype(bool)
