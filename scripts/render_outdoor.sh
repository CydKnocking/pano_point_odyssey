#!/bin/sh
export PATH="/home/knocking/caoyingdian/blender_3.3.0/blender-3.3.0-linux-x64:$PATH"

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
	--export_tracking --sampling_points 5000 --sampling_scene_points 2000
