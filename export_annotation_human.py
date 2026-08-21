import argparse
import glob
import os
import sys


def _run(cmd: str, step: str) -> None:
    """Run a shell command; abort the pipeline on non-zero exit."""
    print('=== {} ==='.format(step))
    print(cmd)
    ret = os.system(cmd)
    # os.system returns a wait-status; on Unix the exit code is in the high byte.
    exit_code = ret >> 8 if isinstance(ret, int) and ret >= 0 else ret
    if ret != 0:
        print('ERROR: step {!r} failed (status={}, exit_code={}). '
              'Stopping pipeline so later stages are not run on incomplete outputs.'.format(
                  step, ret, exit_code), file=sys.stderr)
        sys.exit(1 if exit_code == 0 else exit_code)


def _count_files(pattern: str) -> int:
    return len(glob.glob(pattern))


def _require_render_outputs(output_dir: str, need_erp: bool = False) -> None:
    """Fail fast if Blender did not write the expected render products."""
    images = _count_files(os.path.join(output_dir, 'images', 'frame_*.png'))
    exrs = _count_files(os.path.join(output_dir, 'exr', 'frame_*.exr'))
    cams = _count_files(os.path.join(output_dir, 'cam', 'RT_*.txt'))
    print('Render outputs: images={}, exr={}, cam_RT={}'.format(images, exrs, cams))
    if images == 0 or exrs == 0 or cams == 0:
        print(
            'ERROR: rendering finished without usable outputs under {!r}.\n'
            '  images/frame_*.png: {}\n'
            '  exr/frame_*.exr:    {}\n'
            '  cam/RT_*.txt:       {}\n'
            'Common causes: Ctrl+C / killed Blender during Cycles, GPU/driver crash, '
            'or disk full. Re-run with --rendering; do not continue to --exr/--export_tracking '
            'until images/ and exr/ are present.'.format(output_dir, images, exrs, cams),
            file=sys.stderr)
        sys.exit(1)
    if need_erp:
        erp_imgs = _count_files(os.path.join(output_dir, 'images_erp', 'frame_*.png'))
        erp_depth = _count_files(os.path.join(output_dir, 'depths_erp', 'depth_*.exr'))
        print('ERP outputs: images_erp={}, depths_erp={}'.format(erp_imgs, erp_depth))
        if erp_imgs == 0:
            print('ERROR: --render_erp was set but images_erp/ is empty.', file=sys.stderr)
            sys.exit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--output_dir', type=str, default='./results/outdoor')
    parser.add_argument('--character_root', type=str, metavar='PATH', default='./data/robots/')
    parser.add_argument('--use_character', type=str, metavar='PATH', default=None)
    parser.add_argument('--camera_root', type=str, metavar='PATH',
                        default='./data/camera_trajectory/MannequinChallenge')
    parser.add_argument('--motion_root', type=str, metavar='PATH', default='./data/motions/')
    parser.add_argument('--partnet_root', type=str, metavar='PATH', default='./data/partnet/')
    parser.add_argument('--gso_root', type=str, metavar='PATH', default='./data/GSO/')
    parser.add_argument('--background_hdr_path', type=str, default='./data/hdri/')
    parser.add_argument('--scene_root', type=str,
                        default='./data/blender_assets/hdri_plane_textured.blend',
                        help='Outdoor scene template (use hdri_plane.blend for legacy shadow-catcher ground)')
    parser.add_argument('--floor_texture_root', type=str, default='./data/floor_texture',
                        help='PBR floor materials dir; random one applied to Plane / room floor')
    parser.add_argument('--wall_texture_root', type=str, default='./data/wall_texture',
                        help='Wall materials dir (*/**/*.blend); random one for room walls')
    parser.add_argument('--ceiling_texture_root', type=str, default='./data/ceiling_texture',
                        help='Ceiling materials dir (*/**/*.blend); random one for room ceiling')
    parser.add_argument('--no_front_room', action='store_true', default=False,
                        help='Disable random 3D-FRONT room shell (on by default for outdoor)')
    parser.add_argument('--front_scene_root', type=str,
                        default='./data/3d-front/3D-FRONT-TEST-SCENE')
    parser.add_argument('--num_assets', type=int, default=8)
    parser.add_argument('--num_characters', type=int, default=3,
                        help='Number of human characters to spawn')
    parser.add_argument('--use_gpu', default=False, action='store_true')
    parser.add_argument('--render_engine', type=str, default='CYCLES')
    parser.add_argument('--render_erp', default=False, action='store_true',
                        help='Also render equirectangular panoramic RGB')
    parser.add_argument('--num_frames', type=int, default=300,
                        help='Only generate the first N frames (1..N). Use 0 for the full sequence.')
    parser.add_argument('--force_num', type=int, default=5)
    parser.add_argument('--add_force', default=False, action='store_true')
    parser.add_argument('--force_step', type=int, default=3)
    parser.add_argument('--force_interval', type=int, default=120)
    parser.add_argument('--indoor_scale', action='store_true', default=False)

    # rendering settings
    parser.add_argument('--rendering',  default=False, action='store_true')


    # exr settings
    parser.add_argument('--exr',  default=False, action='store_true')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--frame_idx', type=int, default=1)

    # export obj settings
    parser.add_argument('--export_obj',  default=False, action='store_true')

    # export tracking settings
    parser.add_argument('--export_tracking',  default=False, action='store_true')
    parser.add_argument('--sampling_points', type=int, default=5000)
    parser.add_argument('--sampling_scene_points', type=int, default=1000)
    parser.add_argument('--sampling_room_points', type=int, default=2000,
                        help='Points on 3D-FRONT room shell (walls/ceiling/floor); unused if no front room')
    args = parser.parse_args()


    current_path = os.path.dirname(os.path.realpath(__file__))

    if args.rendering:
        rendering_script = 'blender --background --python {}/render_human.py \
        -- --output_dir {} --character_root {} --partnet_root {} --gso_root {} --background_hdr_path {} --scene_root {} --camera_root {} ' \
                           '--num_assets {} --num_characters {} --render_engine {} --force_num {} ' \
                           '--force_step {} --force_interval {} --num_frames {} --floor_texture_root {} ' \
                           '--wall_texture_root {} --ceiling_texture_root {} --front_scene_root {} '.format(
            current_path, args.output_dir, args.character_root, args.partnet_root, args.gso_root,
            args.background_hdr_path, args.scene_root, args.camera_root, args.num_assets,
            args.num_characters,
            args.render_engine, args.force_num, args.force_step, args.force_interval,
            args.num_frames, args.floor_texture_root, args.wall_texture_root,
            args.ceiling_texture_root, args.front_scene_root)
        if args.use_gpu:
            rendering_script += ' --use_gpu'
        if args.indoor_scale:
            rendering_script += ' --indoor'
        if args.render_erp:
            rendering_script += ' --render_erp'
        if args.no_front_room:
            rendering_script += ' --no_front_room'
        _run(rendering_script, 'blender render')
        _require_render_outputs(args.output_dir, need_erp=args.render_erp)
    elif args.exr or args.export_tracking:
        # Downstream-only runs still need render products.
        _require_render_outputs(args.output_dir, need_erp=False)

    if args.export_obj:
        blend = os.path.join(args.output_dir, 'scene.blend')
        if not os.path.isfile(blend):
            print('ERROR: missing scene.blend at {}'.format(blend), file=sys.stderr)
            sys.exit(1)
        obj_script = 'blender --background --python {}/utils/export_obj.py \
         -- --scene_root {} --output_dir {}'.format(
            current_path, blend, args.output_dir)
        _run(obj_script, 'export_obj')

    if args.exr:
        exr_script = 'python -m utils.openexr_utils --data_dir {} --output_dir {} --batch_size {} --frame_idx {}'.format(
            args.output_dir, args.output_dir + '/exr_img', args.batch_size, args.frame_idx)
        _run(exr_script, 'openexr_utils')

    if args.render_erp:
        erp_depth_script = 'python -m utils.convert_erp_depth --data_dir {} --batch_size {}'.format(
            args.output_dir, args.batch_size)
        _run(erp_depth_script, 'convert_erp_depth')

    if args.export_tracking:
        tracking_script = (
            'python -m utils.gen_tracking --data_root {} --cp_root {} '
            '--sampling_points {} --sampling_scene_points {} --sampling_room_points {}'
        ).format(
            args.output_dir, args.output_dir,
            args.sampling_points, args.sampling_scene_points, args.sampling_room_points)
        _run(tracking_script, 'gen_tracking')
