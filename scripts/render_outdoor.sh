#!/bin/sh
# Single-sequence outdoor + ERP render.
# For indoor rendering, use --no_front_room.
# Usage:
#   bash scripts/render_outdoor.sh
#   bash scripts/render_outdoor.sh --no_front_room
#
# --no_front_room: skip 3D-FRONT room shell (open outdoor Plane + HDRI only).

export PATH="/home/knocking/caoyingdian/blender_3.3.0/blender-3.3.0-linux-x64:$PATH"

NO_FRONT_ROOM=0
while [ $# -gt 0 ]; do
  case "$1" in
    --no_front_room) NO_FRONT_ROOM=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--no_front_room]"
      exit 0
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 1
      ;;
  esac
done

EXTRA_ARGS=""
if [ "$NO_FRONT_ROOM" -eq 1 ]; then
  EXTRA_ARGS="--no_front_room"
fi

python export_annotation_human.py --output_dir ./results/outdoor_erp --rendering --add_force --use_gpu --render_erp \
	--scene_root ./data/blender_assets/hdri_plane.blend \
	--floor_texture_root ./data/floor_texture \
	--wall_texture_root ./data/wall_texture \
	--ceiling_texture_root ./data/ceiling_texture \
	--front_scene_root ./data/3d-front/3D-FRONT-TEST-SCENE \
	--num_assets 12 \
	--num_characters 5 \
	--num_frames 300 \
	--exr --export_obj \
	--export_tracking --sampling_points 5000 --sampling_scene_points 2000 --sampling_room_points 2000 \
	$EXTRA_ARGS
