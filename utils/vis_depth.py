"""Interactive depth viewer (OpenCV).

Hover to read per-pixel depth; press ``a`` for next frame, ``q`` to quit.

Examples:
  python -m utils.vis_depth --data_root ./results/outdoor_erp
  python -m utils.vis_depth --data_root /path/to/seq_00000 --source erp
  python -m utils.vis_depth --data_root ./results/outdoor_erp --source pinhole --max_depth 100
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import cv2
import numpy as np

DEPTH_BG = 1e9


def load_depth(path: Path) -> np.ndarray:
  """Load float HxW depth from .tiff / .exr / 16-bit .png."""
  path = Path(path)
  suffix = path.suffix.lower()

  if suffix in {'.tif', '.tiff'}:
    from utils.file_io import read_tiff
    depth = read_tiff(path)
    if depth.ndim == 3:
      depth = depth[..., 0]
    return depth.astype(np.float32)

  if suffix == '.exr':
    import Imath
    import OpenEXR
    exr = OpenEXR.InputFile(str(path))
    header = exr.header()
    window = header['dataWindow']
    w = window.max.x - window.min.x + 1
    h = window.max.y - window.min.y + 1
    chs = header['channels']
    name = 'R' if 'R' in chs else sorted(chs.keys())[0]
    arr = np.frombuffer(
        exr.channel(name, Imath.PixelType(Imath.PixelType.FLOAT)),
        dtype=np.float32).reshape(h, w)
    return arr

  if suffix == '.png':
    # 16-bit visualization PNGs are scaled; prefer tiff/exr when available.
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
      raise RuntimeError('Failed to read {}'.format(path))
    if img.ndim == 3:
      img = img[..., 0]
    return img.astype(np.float32)

  raise ValueError('Unsupported depth file: {}'.format(path))


def list_depth_files(data_root: Path, source: str) -> list[Path]:
  data_root = Path(data_root)
  if source == 'erp':
    folder = data_root / 'depths_erp'
    # Prefer metric float files over viz png
    files = sorted(folder.glob('depth_*.tiff'))
    if not files:
      files = sorted(folder.glob('depth_*.exr'))
    if not files:
      files = sorted(folder.glob('depth_*.png'))
  elif source == 'pinhole':
    folder = data_root / 'depths'
    files = sorted(folder.glob('depth_*.png'))
    # Also try exr_img float tiffs
    if not files:
      folder = data_root / 'exr_img'
      files = sorted(folder.glob('depth_*.tiff'))
  else:
    raise ValueError('source must be erp or pinhole')

  if not files:
    raise FileNotFoundError(
        'No depth files under {} (source={})'.format(data_root, source))
  return [Path(p) for p in files]


def colorize_depth(depth: np.ndarray, max_depth: float | None) -> np.ndarray:
  valid = np.isfinite(depth) & (depth > 1e-6) & (depth < DEPTH_BG)
  vis = np.zeros(depth.shape, dtype=np.float32)
  if not np.any(valid):
    return np.zeros((*depth.shape, 3), dtype=np.uint8)

  d = depth.copy()
  d[~valid] = 0
  lo = float(np.percentile(d[valid], 1))
  if max_depth is not None and max_depth > 0:
    hi = float(max_depth)
  else:
    hi = float(np.percentile(d[valid], 99))
  if hi <= lo:
    hi = lo + 1e-3

  norm = np.clip((d - lo) / (hi - lo), 0, 1)
  norm[~valid] = 0
  u8 = (norm * 255).astype(np.uint8)
  colored = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
  colored[~valid] = 0
  return colored


class DepthViewer:
  def __init__(self, files: list[Path], max_depth: float | None = None):
    self.files = files
    self.max_depth = max_depth
    self.idx = 0
    self.depth = None
    self.display = None
    self.window = 'depth_viewer'
    self.mouse_xy = (0, 0)

  def _depth_at(self, x: int, y: int) -> float | None:
    if self.depth is None:
      return None
    h, w = self.depth.shape[:2]
    if x < 0 or y < 0 or x >= w or y >= h:
      return None
    v = float(self.depth[y, x])
    if not np.isfinite(v) or v <= 0 or v >= DEPTH_BG:
      return None
    return v

  def _on_mouse(self, event, x, y, flags, param):
    if event == cv2.EVENT_MOUSEMOVE:
      self.mouse_xy = (x, y)

  def _compose_frame(self) -> np.ndarray:
    assert self.display is not None and self.depth is not None
    img = self.display.copy()
    x, y = self.mouse_xy
    d = self._depth_at(x, y)
    name = self.files[self.idx].name
    lines = [
        '[{}/{}] {}'.format(self.idx + 1, len(self.files), name),
        'a: next | q: quit',
    ]
    if d is None:
      lines.append('({}, {})  depth: invalid / bg'.format(x, y))
    else:
      lines.append('({}, {})  depth: {:.4f} m'.format(x, y, d))

    overlay = img.copy()
    pad = 8
    box_h = 18 * len(lines) + 2 * pad
    box_w = min(img.shape[1], 520)
    cv2.rectangle(overlay, (0, 0), (box_w, box_h), (0, 0, 0), -1)
    img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
    for i, text in enumerate(lines):
      cv2.putText(img, text, (pad, pad + 16 + i * 18),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    # crosshair
    if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
      cv2.drawMarker(img, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 12, 1)
    return img

  def load(self, idx: int):
    self.idx = idx % len(self.files)
    path = self.files[self.idx]
    self.depth = load_depth(path)
    self.display = colorize_depth(self.depth, self.max_depth)
    print('loaded {}  shape={}  valid_min={:.4f}  valid_max={:.4f}'.format(
        path,
        self.depth.shape,
        float(np.min(self.depth[(self.depth > 0) & (self.depth < DEPTH_BG)]))
        if np.any((self.depth > 0) & (self.depth < DEPTH_BG)) else float('nan'),
        float(np.max(self.depth[(self.depth > 0) & (self.depth < DEPTH_BG)]))
        if np.any((self.depth > 0) & (self.depth < DEPTH_BG)) else float('nan'),
    ))

  def run(self, start: int = 0):
    cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(self.window, self._on_mouse)
    self.load(start)

    while True:
      frame = self._compose_frame()
      cv2.imshow(self.window, frame)
      key = cv2.waitKey(30) & 0xFF
      if key == ord('q') or key == 27:  # q or ESC
        break
      if key == ord('a'):
        if self.idx + 1 >= len(self.files):
          print('already at last frame')
        else:
          self.load(self.idx + 1)

    cv2.destroyAllWindows()


def main():
  parser = argparse.ArgumentParser(description='Interactive depth map viewer')
  parser.add_argument('--data_root', type=str, required=True,
                      help='Sequence folder (contains depths_erp/ or depths/)')
  parser.add_argument('--source', type=str, default='erp', choices=['erp', 'pinhole'],
                      help='erp → depths_erp; pinhole → depths/ or exr_img/')
  parser.add_argument('--max_depth', type=float, default=None,
                      help='Colormap upper clip in meters (default: p99 of frame)')
  parser.add_argument('--start', type=int, default=0, help='Start frame index (0-based in file list)')
  args = parser.parse_args()

  files = list_depth_files(Path(args.data_root), args.source)
  print('found {} depth files under {}'.format(len(files), args.data_root))
  viewer = DepthViewer(files, max_depth=args.max_depth)
  viewer.run(start=args.start)


if __name__ == '__main__':
  main()
