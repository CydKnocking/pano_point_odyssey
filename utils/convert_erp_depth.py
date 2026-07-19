"""Convert ERP radial-depth OpenEXR files to TIFF + visualization PNG.

Mirrors the perspective depth export in ``utils.file_io.write_depth_batch``:
  - ``depth_XXXX.tiff``: float32 radial distance (metric / Blender units)
  - ``depth_XXXX.png``: 16-bit visualization scaled to [min, max]
"""
import argparse
import glob
import os
import re

import Imath
import OpenEXR
import numpy as np
from tqdm import tqdm

from utils.file_io import DEPTH_MAX, write_scaled_png, write_tiff


def read_erp_depth_exr(path: str) -> np.ndarray:
  """Read a single-channel / RGB depth EXR written by the ERP File Output node."""
  exr = OpenEXR.InputFile(path)
  header = exr.header()
  window = header["dataWindow"]
  width = window.max.x - window.min.x + 1
  height = window.max.y - window.min.y + 1
  channels = header["channels"]

  # Prefer R, then first available channel (Blender often writes R/G/B duplicates).
  if "R" in channels:
    channel_name = "R"
  elif "Y" in channels:
    channel_name = "Y"
  elif "V" in channels:
    channel_name = "V"
  else:
    channel_name = sorted(channels.keys())[0]

  array = np.frombuffer(
      exr.channel(channel_name, Imath.PixelType(Imath.PixelType.FLOAT)),
      dtype=np.float32)
  array = array.reshape(height, width).astype(np.float32)
  # Background / miss often stores a huge sentinel; clamp for display consistency.
  array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
  return array[..., None]


def _frame_index_from_name(path: str) -> int:
  match = re.search(r"depth_(\d+)\.exr$", os.path.basename(path))
  if not match:
    raise ValueError("Unexpected ERP depth filename: {}".format(path))
  return int(match.group(1))


def convert_erp_depths(data_dir: str, batch_size: int = 64) -> None:
  del batch_size  # kept for CLI compatibility with openexr_utils
  depth_dir = os.path.join(data_dir, "depths_erp")
  if not os.path.isdir(depth_dir):
    print("No depths_erp directory at {}, skip ERP depth conversion".format(depth_dir))
    return

  exr_files = sorted(glob.glob(os.path.join(depth_dir, "depth_*.exr")))
  if not exr_files:
    print("No depth_*.exr under {}, skip".format(depth_dir))
    return

  print("Converting {} ERP depth EXRs in {}".format(len(exr_files), depth_dir))
  for path in tqdm(exr_files):
    frame_idx = _frame_index_from_name(path)
    depth = read_erp_depth_exr(path)  # H,W,1

    tiff_path = os.path.join(depth_dir, "depth_{:04d}.tiff".format(frame_idx))
    png_path = os.path.join(depth_dir, "depth_{:04d}.png".format(frame_idx))
    write_tiff(depth, tiff_path)

    vis = depth.copy()
    d_min = np.min(vis)
    vis[vis > DEPTH_MAX] = 0
    d_max = np.max(vis)
    write_scaled_png(vis, png_path, min=d_min, max=d_max)

  print("ERP depth TIFF/PNG written to {}".format(depth_dir))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Convert ERP depth EXR to TIFF/PNG")
  parser.add_argument("--data_dir", type=str, required=True,
                      help="Result directory containing depths_erp/")
  parser.add_argument("--batch_size", type=int, default=64)
  args = parser.parse_args()
  convert_erp_depths(args.data_dir, batch_size=args.batch_size)
