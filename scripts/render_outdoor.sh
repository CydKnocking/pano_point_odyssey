#!/bin/sh
export PATH="/home/knocking/caoyingdian/blender_3.3.0/blender-3.3.0-linux-x64:$PATH"

python export_annotation_human.py --output_dir ./results/outdoor --rendering --use_gpu \
	--exr --export_obj \
	--export_tracking --sampling_points 5000 --sampling_scene_points 2000