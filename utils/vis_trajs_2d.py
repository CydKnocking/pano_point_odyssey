"""Visualize trajs_2d from annotations.npz on pinhole RGB frames and write an mp4."""

import argparse
import glob
import os

import cv2
import numpy as np
from matplotlib import cm
from tqdm import tqdm


def farthest_point_sampling(p, K):
    """Greedy farthest point sampling. p: (N, 2), returns points and indices."""
    K = min(K, p.shape[0])
    farthest_point = np.zeros((K, 2), dtype=np.float64)
    idx = []
    max_idx = int(np.random.randint(0, p.shape[0]))
    farthest_point[0] = p[max_idx]
    idx.append(max_idx)
    for i in range(1, K):
        pairwise = np.linalg.norm(p[:, None, :] - farthest_point[None, :i, :], axis=2)
        distance = pairwise.min(axis=1)
        max_idx = int(np.argmax(distance))
        farthest_point[i] = p[max_idx]
        idx.append(max_idx)
    return farthest_point, idx


def resolve_rgb_list(data_root, n_frames):
    """Prefer rgbs/ (aligned 1:1 with trajs); else images/ skipping first frame."""
    rgbs_dir = os.path.join(data_root, 'rgbs')
    images_dir = os.path.join(data_root, 'images')

    if os.path.isdir(rgbs_dir):
        imgs = sorted(glob.glob(os.path.join(rgbs_dir, 'rgb_*.jpg')))
        if not imgs:
            imgs = sorted(glob.glob(os.path.join(rgbs_dir, '*.jpg')))
            imgs += sorted(glob.glob(os.path.join(rgbs_dir, '*.png')))
            imgs = sorted(set(imgs))
        if len(imgs) >= n_frames:
            return imgs[:n_frames], 'rgbs'

    if os.path.isdir(images_dir):
        imgs = sorted(glob.glob(os.path.join(images_dir, 'frame_*.png')))
        if not imgs:
            imgs = sorted(glob.glob(os.path.join(images_dir, '*.png')))
            imgs += sorted(glob.glob(os.path.join(images_dir, '*.jpg')))
            imgs = sorted(set(imgs))
        # Blender dumps one extra leading frame vs tracking
        if len(imgs) == n_frames + 1:
            imgs = imgs[1:]
        if len(imgs) >= n_frames:
            return imgs[:n_frames], 'images'

    raise FileNotFoundError(
        f'Cannot find {n_frames} pinhole RGB frames under {data_root}/rgbs or {data_root}/images'
    )


def writing_video(rgb_list, save_path, frame_rate=24):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    h, w, _ = rgb_list[0].shape
    out = cv2.VideoWriter(save_path, fourcc, frame_rate, (w, h))
    for img in rgb_list:
        out.write(img)
    out.release()


def visualize_trajs_2d(
    data_root,
    sample_points=150,
    trail_len=48,
    linewidth=2,
    cmap='spring',
    frame_rate=24,
    seed=128,
    save_frames=False,
):
    np.random.seed(seed)
    ann_path = os.path.join(data_root, 'annotations.npz')
    if not os.path.isfile(ann_path):
        raise FileNotFoundError(ann_path)

    data = np.load(ann_path)
    trajs_2d = data['trajs_2d'].astype(np.float32)   # T, N, 2
    vis = data['visibilities'].astype(np.float32)    # T, N
    T, N, _ = trajs_2d.shape

    img_list, src = resolve_rgb_list(data_root, T)
    print(f'frames={T}, points={N}, rgb_source={src}, images={len(img_list)}')

    # keep points visible on frame 0
    cand = np.where(vis[0] == 1)[0]
    if cand.size == 0:
        raise RuntimeError('No visible points on frame 0')
    xy = trajs_2d[:, cand]       # T, Nv, 2
    vv = vis[:, cand]            # T, Nv
    print(f'visible on frame 0: {xy.shape[1]}')

    _, sample_idx = farthest_point_sampling(xy[0], sample_points)
    sample_idx = np.asarray(sample_idx, dtype=np.int64)
    xy = xy[:, sample_idx]       # T, K, 2
    vv = vv[:, sample_idx]       # T, K
    K = xy.shape[1]
    print(f'sampled {K} trajectories')

    # Precompute trail colors (BGR) once
    color_map = cm.get_cmap(cmap)
    colors = np.zeros((trail_len, 3), dtype=np.uint8)
    for s in range(trail_len):
        rgb = np.array(color_map(s / max(1.0, float(trail_len - 2)))[:3]) * 255
        colors[s] = (int(rgb[2]), int(rgb[1]), int(rgb[0]))  # BGR

    out_dir = os.path.join(data_root, 'traj_vis')
    os.makedirs(out_dir, exist_ok=True)
    mp4_path = os.path.join(out_dir, 'trajs_2d.mp4')

    # Stream frames: load -> draw -> write (avoid holding all frames)
    h0, w0 = cv2.imread(img_list[0]).shape[:2]
    writer = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*'mp4v'), frame_rate, (w0, h0))

    for t in tqdm(range(T), desc='draw+write'):
        img = cv2.imread(img_list[t])
        if img is None:
            raise RuntimeError(f'Failed to read {img_list[t]}')
        H, W = img.shape[:2]
        t0 = max(0, t - trail_len + 1)
        # for each sampled point, draw trail ending at t
        # visibility: 1=visible, 0=occluded, 2=invalid
        for k in range(K):
            # trail segments: skip invalid endpoints; allow occluded (0)
            for s in range(t0, t):
                if vv[s, k] > 1 or vv[s + 1, k] > 1:
                    continue
                x0, y0 = xy[s, k]
                x1, y1 = xy[s + 1, k]
                if not (0 <= x0 < W and 0 <= y0 < H and 0 <= x1 < W and 0 <= y1 < H):
                    continue
                cidx = s - t0
                c = tuple(int(v) for v in colors[min(cidx, trail_len - 1)])
                cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), c, linewidth, cv2.LINE_AA)
            # endpoint: filled if visible, hollow if occluded/invisible
            x, y = xy[t, k]
            if not (0 <= x < W and 0 <= y < H):
                continue
            c = tuple(int(v) for v in colors[min(t - t0, trail_len - 1)])
            radius = linewidth + 1
            if vv[t, k] == 1:
                cv2.circle(img, (int(x), int(y)), radius, c, -1)
            else:
                # occluded (0) or invalid-but-in-frame (2): hollow ring
                cv2.circle(img, (int(x), int(y)), radius, c, max(1, linewidth), cv2.LINE_AA)

        writer.write(img)
        if save_frames:
            cv2.imwrite(os.path.join(out_dir, f'tracking_{t:04d}.png'), img)

    writer.release()
    print(f'saved {mp4_path}')
    return mp4_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Draw trajs_2d on pinhole RGB and write mp4')
    parser.add_argument('--data_root', type=str, required=True,
                        help='Sequence folder containing annotations.npz and rgbs/ or images/')
    parser.add_argument('--sample_points', type=int, default=150)
    parser.add_argument('--trail_len', type=int, default=48, help='Trajectory trail length in frames')
    parser.add_argument('--linewidth', type=int, default=2)
    parser.add_argument('--cmap', type=str, default='spring')
    parser.add_argument('--frame_rate', type=int, default=24)
    parser.add_argument('--seed', type=int, default=128)
    parser.add_argument('--save_frames', action='store_true')
    args = parser.parse_args()

    visualize_trajs_2d(
        args.data_root,
        sample_points=args.sample_points,
        trail_len=args.trail_len,
        linewidth=args.linewidth,
        cmap=args.cmap,
        frame_rate=args.frame_rate,
        seed=args.seed,
        save_frames=args.save_frames,
    )
