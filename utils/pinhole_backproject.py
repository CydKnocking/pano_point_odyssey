"""Back-project one perspective (pinhole) RGB + depth frame to a colored PLY.

Pipeline:
  1) Pixel + depth (planar Z from Cycles) → 3D points in **Blender camera** coords
  2) Apply ``cam/RT_XXXX.txt`` (``matrix_world.inverted()``, world→camera)
     → transform to **world** coordinates
  3) Save world-frame colored PLY

Inputs (under ``--data_dir``):
  images/frame_XXXX.png
  exr/frame_XXXX.exr          # multilayer; uses channel Depth.V
  cam/K_XXXX.txt
  cam/RT_XXXX.txt

Blender camera looks along -Z (Y up). Cycles Depth.V is the positive distance
to the camera plane (= |-Z_cam|). With intrinsics K:
  X =  (u+0.5 - cx) / fx * Z
  Y = -(v+0.5 - cy) / fy * Z
  Z = -Z
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


DEPTH_BG = 1e9  # Cycles background / miss sentinel (~1e10)


def load_depth_exr(path: Path) -> np.ndarray:
  """Load planar depth HxW from multilayer EXR channel ``Depth.V`` (.exr only)."""
  import Imath
  import OpenEXR

  path = Path(path)
  if path.suffix.lower() != '.exr':
    raise ValueError('Depth must be .exr, got: {}'.format(path))

  exr = OpenEXR.InputFile(str(path))
  header = exr.header()
  window = header['dataWindow']
  w = window.max.x - window.min.x + 1
  h = window.max.y - window.min.y + 1
  chs = header['channels']

  if 'Depth.V' in chs:
    name = 'Depth.V'
  elif 'R' in chs:
    name = 'R'
  else:
    name = sorted(chs.keys())[0]
    print('WARNING: using channel {!r} (expected Depth.V)'.format(name))

  arr = np.frombuffer(
      exr.channel(name, Imath.PixelType(Imath.PixelType.FLOAT)),
      dtype=np.float32).reshape(h, w)
  return arr


def as_rt4(rt: np.ndarray) -> np.ndarray:
  rt = np.asarray(rt, dtype=np.float64)
  if rt.shape == (4, 4):
    return rt
  if rt.shape == (3, 4):
    out = np.eye(4, dtype=np.float64)
    out[:3, :] = rt
    return out
  raise ValueError('RT must be 3x4 or 4x4, got {}'.format(rt.shape))


def camera_to_world(points_cam: np.ndarray, rt_w2c: np.ndarray) -> np.ndarray:
  """Nx3 camera-frame points → world via inv(W2C)."""
  rt_w2c = as_rt4(rt_w2c)
  c2w = np.linalg.inv(rt_w2c)
  ones = np.ones((points_cam.shape[0], 1), dtype=np.float64)
  pts_h = np.concatenate([points_cam.astype(np.float64), ones], axis=1)
  return (c2w @ pts_h.T).T[:, :3].astype(np.float32)


def camera_center_world(rt_w2c: np.ndarray) -> np.ndarray:
  rt_w2c = as_rt4(rt_w2c)
  R, t = rt_w2c[:3, :3], rt_w2c[:3, 3]
  return (-R.T @ t).astype(np.float64)


def backproject_pinhole_camera(
    rgb: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    max_depth: float = 500.0,
    min_depth: float = 1e-3,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
  """Pinhole RGB + planar Z → points in Blender camera coords + RGB colors."""
  assert rgb.ndim == 3 and rgb.shape[2] == 3
  h, w = depth.shape[:2]
  assert rgb.shape[0] == h and rgb.shape[1] == w

  K = np.asarray(K, dtype=np.float64)
  fx, fy = K[0, 0], K[1, 1]
  cx, cy = K[0, 2], K[1, 2]

  depth = depth.astype(np.float32)
  if depth.ndim == 3:
    depth = depth[..., 0]

  valid = np.isfinite(depth) & (depth > min_depth) & (depth < max_depth) & (depth < DEPTH_BG)
  if stride > 1:
    mask = np.zeros_like(valid)
    mask[::stride, ::stride] = True
    valid &= mask

  ys, xs = np.where(valid)
  z = depth[ys, xs].astype(np.float64)
  # Pixel centers; image v grows downward, Blender Y grows upward.
  x_cam = (xs.astype(np.float64) + 0.5 - cx) / fx * z
  y_cam = -(ys.astype(np.float64) + 0.5 - cy) / fy * z
  z_cam = -z
  pts_cam = np.stack([x_cam, y_cam, z_cam], axis=1).astype(np.float32)
  colors = rgb[ys, xs, ::-1].astype(np.uint8)  # BGR → RGB
  return pts_cam, colors


def backproject_pinhole(
    rgb: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    rt_w2c: np.ndarray,
    max_depth: float = 500.0,
    min_depth: float = 1e-3,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Return (world points, camera points, colors)."""
  pts_cam, colors = backproject_pinhole_camera(
      rgb, depth, K, max_depth=max_depth, min_depth=min_depth, stride=stride)
  pts_world = camera_to_world(pts_cam, rt_w2c)
  return pts_world, pts_cam, colors


def write_ply_rgb(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  n = points.shape[0]
  with open(path, 'w') as f:
    f.write('ply\n')
    f.write('format ascii 1.0\n')
    f.write('element vertex {}\n'.format(n))
    f.write('property float x\n')
    f.write('property float y\n')
    f.write('property float z\n')
    f.write('property uchar red\n')
    f.write('property uchar green\n')
    f.write('property uchar blue\n')
    f.write('end_header\n')
    for (x, y, z), (r, g, b) in zip(points, colors):
      f.write('{:.6f} {:.6f} {:.6f} {} {} {}\n'.format(x, y, z, int(r), int(g), int(b)))


def main():
  parser = argparse.ArgumentParser(
      description='Pinhole RGB+depth EXR → world-frame colored PLY')
  parser.add_argument('--data_dir', type=str, default='./results/outdoor_erp')
  parser.add_argument('--frame', type=int, default=1,
                      help='Frame index (frame_XXXX / RT_XXXX / K_XXXX)')
  parser.add_argument('--max_depth', type=float, default=500.0)
  parser.add_argument('--min_depth', type=float, default=1e-3)
  parser.add_argument('--stride', type=int, default=2,
                      help='Subsample pixels (1=full, 2≈1/4 points)')
  parser.add_argument('--output', type=str, default=None,
                      help='World-frame .ply (default: data_dir/pinhole_ply/frame_XXXX.ply)')
  parser.add_argument('--also_save_camera_ply', action='store_true')
  args = parser.parse_args()

  data_dir = Path(args.data_dir)
  frame = args.frame
  rgb_path = data_dir / 'images' / 'frame_{:04d}.png'.format(frame)
  depth_path = data_dir / 'exr' / 'frame_{:04d}.exr'.format(frame)
  k_path = data_dir / 'cam' / 'K_{:04d}.txt'.format(frame)
  rt_path = data_dir / 'cam' / 'RT_{:04d}.txt'.format(frame)

  for p in (rgb_path, depth_path, k_path, rt_path):
    if not p.exists():
      raise FileNotFoundError(p)

  rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
  depth = load_depth_exr(depth_path)
  if rgb.shape[0] != depth.shape[0] or rgb.shape[1] != depth.shape[1]:
    raise ValueError('RGB {} vs depth {} size mismatch'.format(rgb.shape, depth.shape))

  K = np.loadtxt(k_path)
  rt = as_rt4(np.loadtxt(rt_path))

  print('RGB:', rgb_path, rgb.shape)
  print('Depth:', depth_path, depth.shape,
        'range [{:.3f}, {:.3f}]'.format(float(np.min(depth[depth < DEPTH_BG])),
                                        float(np.max(depth[depth < DEPTH_BG]))))
  print('K:', k_path)
  print('RT (world→camera):', rt_path)
  cam_c = camera_center_world(rt)
  print('Camera center in world: [{:.4f}, {:.4f}, {:.4f}]'.format(*cam_c))

  pts_world, pts_cam, colors = backproject_pinhole(
      rgb, depth, K, rt,
      max_depth=args.max_depth, min_depth=args.min_depth, stride=args.stride)
  print('Valid points:', pts_world.shape[0])
  print('Camera-frame point centroid: [{:.4f}, {:.4f}, {:.4f}]'.format(*pts_cam.mean(0)))
  print('World-frame point centroid:  [{:.4f}, {:.4f}, {:.4f}]'.format(*pts_world.mean(0)))

  out = Path(args.output) if args.output else (
      data_dir / 'pinhole_ply' / 'frame_{:04d}.ply'.format(frame))
  write_ply_rgb(out, pts_world, colors)
  print('Wrote WORLD-frame PLY:', out)

  if args.also_save_camera_ply:
    out_cam = out.with_name(out.stem + '_camera' + out.suffix)
    write_ply_rgb(out_cam, pts_cam, colors)
    print('Wrote CAMERA-frame PLY:', out_cam)


if __name__ == '__main__':
  main()
