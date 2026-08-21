import numpy as np
import json
import os
import math
import argparse
from typing import Any, Dict, Optional, Sequence, Union
import mathutils
import bpy
import time
import sys
import glob
import json

FOCAL_LENGTH = 30
SENSOR_WIDTH = 50
RESULOUTION_X = 960
RESULOUTION_Y = 540
ERP_RESOLUTION_X = 1920
ERP_RESOLUTION_Y = 960

# randomize np seed using time
np.random.seed(int(time.time()))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class Blender_render():
    def __init__(self,
                 scratch_dir=None,
                 partnet_path=None,
                 GSO_path=None,
                 character_path=None,
                 use_character=None,
                 motion_path=None,
                 camera_path=None,
                 render_engine='BLENDER_EEVEE',
                 adaptive_sampling=False,
                 use_denoising=True,
                 samples_per_pixel=128,
                 num_assets=2,
                 num_characters=3,
                 background_hdr_path=None,
                 custom_scene=None,
                 use_gpu: bool = False,
                 use_indoor_cam: bool = False,
                 add_force: bool = False,
                 force_step: int = 3,
                 force_num: int = 3,
                 force_interval: int = 200,
                 views: int = 1,
                 render_erp: bool = False,
                 num_frames: int = 300,
                 floor_texture_path: str = None,
                 wall_texture_path: str = None,
                 ceiling_texture_path: str = None,
                 use_front_room: bool = True,
                 front_scene_root: str = './data/3d-front/3D-FRONT-TEST-SCENE',
                 ):
        self.blender_scene = bpy.context.scene
        self.render_engine = render_engine
        self.use_gpu = use_gpu
        self.scale_factor = 10 if not use_indoor_cam else 1
        self.render_erp = render_erp
        self.camera_erp = None
        # 0 or negative = render the full motion sequence
        self.num_frames = num_frames
        self.floor_texture_path = floor_texture_path
        self.wall_texture_path = wall_texture_path
        self.ceiling_texture_path = ceiling_texture_path
        # Outdoor: optionally enclose the scene in a random 3D-FRONT room shell.
        self.use_front_room = use_front_room and (not use_indoor_cam)
        self.front_scene_root = front_scene_root
        self.front_room_objs = []
        self.front_room_root = None
        self.front_room_source = None
        # World-axis AABB (mins, maxs) of the static room interior used for clamping.
        self.front_room_bounds = None


        self.set_render_engine()
        hdr_list = os.listdir(background_hdr_path)
        hdr_list = [os.path.join(background_hdr_path, x) for x in hdr_list if '.hdr' in x or '.exr' in x]
        self.scratch_dir = scratch_dir
        self.background_hdr_path = np.random.choice(hdr_list)
        self.GSO_path = GSO_path
        self.partnet_path = partnet_path
        self.character_path = character_path
        self.use_character = use_character
        self.num_characters = max(int(num_characters), 1)
        self.characters = []          # collections
        self.skeletons = []           # armatures
        self.character_names = []     # source folder / blend names
        self.character_mesh_groups = []  # per-character mesh lists
        self.motion_path = motion_path
        self.GSO_path = GSO_path
        self.camera_path = camera_path
        self.motion_dataset = ['CMU'] # ['TotalCapture', 'DanceDB', 'CMU', 'MoSh', 'SFU']
        self.motion_speed = {'TotalCapture': 1 / 1.5, 'DanceDB': 1.0, 'CMU': 1.0, 'MoSh': 1.0 / 1.2, 'SFU': 1.0 / 1.2}

        self.force_step = force_step
        self.force_num = force_num
        self.force_interval = force_interval
        self.add_force = add_force

        self.num_assets = num_assets
        # set scene
        assert custom_scene is not None
        print("Loading scene from '%s'" % custom_scene)
        bpy.ops.wm.open_mainfile(filepath=custom_scene)

        self.obj_set = set(bpy.context.scene.objects)
        self.assets_set = []
        self.gso_force = []
        self.setup_scene()
        if self.render_erp:
            self.setup_erp_camera()

        self.activate_render_passes(normal=True, optical_flow=True, segmentation=True, uv=True)

        self.adaptive_sampling = adaptive_sampling  # speeds up rendering
        self.use_denoising = use_denoising  # improves the output quality
        self.samples_per_pixel = samples_per_pixel

        self.exr_output_node = self.set_up_exr_output_node()
        self.erp_depth_output_node = None
        if self.render_erp:
            self.erp_depth_output_node = self.set_up_erp_depth_output_node()

        self.views = views

        # self.blender_scene.render.resolution_percentage = 100
        if background_hdr_path:
            print('loading hdr from:', self.background_hdr_path)
            self.load_background_hdr(self.background_hdr_path)

        if self.floor_texture_path:
            self.apply_random_floor_texture(self.floor_texture_path)

        if self.use_front_room:
            self.add_random_front_room()

        # save blend file
        os.makedirs(scratch_dir, exist_ok=True)
        absolute_path = os.path.abspath(scratch_dir)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(absolute_path, 'scene.blend'))

    def set_render_engine(self):
        bpy.context.scene.render.engine = self.render_engine
        print("Using render engine: {}".format(self.render_engine))
        if self.use_gpu:
            print("----------------------------------------------")
            print('setting up gpu ......')

            bpy.context.scene.cycles.device = "GPU"
            for scene in bpy.data.scenes:
                print(scene.name)
                scene.cycles.device = 'GPU'

            # if cuda arch use cuda, else use metal
            bpy.context.preferences.addons["cycles"].preferences.compute_device_type = "CUDA"

            bpy.context.preferences.addons["cycles"].preferences.get_devices()
            print(bpy.context.preferences.addons["cycles"].preferences.compute_device_type)

            bpy.context.preferences.addons["cycles"].preferences.get_devices()
            for d in bpy.context.preferences.addons["cycles"].preferences.devices:
                d.use = True
                print("Device '{}' type {} : {}".format(d.name, d.type, d.use))
            print('setting up gpu done')
            print("----------------------------------------------")

    def setup_scene(self):
        bpy.ops.object.camera_add()
        self.camera = bpy.data.objects["Camera"]

        # adjust gravity
        bpy.context.scene.gravity *= self.scale_factor

        # setup camera
        self.cam_loc = mathutils.Vector((np.random.uniform(-3, -3.5) * np.random.choice((-1, 1)), np.random.uniform(-3, -3.5) * np.random.choice((-1, 1)),
                                    np.random.uniform(1, 2.5))) * self.scale_factor
        self.cam_lookat = mathutils.Vector((0, 0, 0.5)) * self.scale_factor
        self.set_cam(self.cam_loc, self.cam_lookat)
        self.camera.data.lens = FOCAL_LENGTH
        self.camera.data.clip_end = 10000
        self.camera.data.sensor_width = SENSOR_WIDTH

        # setup scene
        bpy.context.scene.render.resolution_x = RESULOUTION_X
        bpy.context.scene.render.resolution_y = RESULOUTION_Y
        bpy.context.scene.render.resolution_percentage = 100
        # setup render sampling
        bpy.context.scene.cycles.samples = 64
        # setup framerate
        bpy.context.scene.render.fps = 30

        # scale boundingbox object
        if 'Cube' in bpy.data.objects.keys():
            bpy.data.objects['Cube'].location *= self.scale_factor
            bpy.data.objects['Cube'].scale *= self.scale_factor
            # apply scale
            bpy.context.view_layer.objects.active = bpy.data.objects['Cube']
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

        # setup area light
        bpy.ops.object.light_add(type='AREA', align='WORLD',
                                 location=mathutils.Vector((np.random.uniform(-5, 5), np.random.uniform(-5, 5), np.random.uniform(4, 5))) * self.scale_factor)
        self.light = bpy.data.objects["Area"]
        self.light.data.energy = 1000 * self.scale_factor

        # add camera to scene
        bpy.context.scene.camera = self.camera

        # disable gravity
        # bpy.context.scene.gravity = (0, 0, 0)

        # load assets
        self.load_assets()


    def set_cam(self, cam_loc, point):
        self.camera.location = self.cam_loc
        direction = point - cam_loc
        rot_quat = direction.to_track_quat('-Z', 'Y')
        self.camera.rotation_euler = rot_quat.to_euler()

    def setup_erp_camera(self):
        """Create an equirectangular camera that shares the perspective camera pose."""
        if self.render_engine != 'CYCLES':
            print('WARNING: ERP panorama requires CYCLES; skipping setup_erp_camera '
                  '(render_engine={!r})'.format(self.render_engine))
            self.render_erp = False
            return

        bpy.ops.object.camera_add()
        self.camera_erp = bpy.context.object
        self.camera_erp.name = 'CameraERP'
        self.camera_erp.data.name = 'CameraERP'
        self.camera_erp.data.type = 'PANO'
        self.camera_erp.data.cycles.panorama_type = 'EQUIRECTANGULAR'
        self.camera_erp.data.clip_end = self.camera.data.clip_end

        # Follow the perspective camera pose (including baked keyframes).
        constraint = self.camera_erp.constraints.new(type='COPY_TRANSFORMS')
        constraint.target = self.camera
        bpy.context.scene.camera = self.camera
        print('ERP camera ready ({}x{})'.format(ERP_RESOLUTION_X, ERP_RESOLUTION_Y))

    def activate_render_passes(self,
            normal: bool = True,
            optical_flow: bool = True,
            segmentation: bool = True,
            uv: bool = True,
            depth: bool = True):
            # We use two separate view layers
            # 1) the default view layer renders the image and uses many samples per pixel
            # 2) the aux view layer uses only 1 sample per pixel to avoid anti-aliasing

            # Starting in Blender 3.0 the depth-pass must be activated separately
        if depth:
            default_view_layer = bpy.context.scene.view_layers[0]
            default_view_layer.use_pass_z = True

        aux_view_layer = bpy.context.scene.view_layers.new("AuxOutputs")
        aux_view_layer.samples = 1  # only use 1 ray per pixel to disable anti-aliasing
        aux_view_layer.use_pass_z = False  # no need for a separate z-pass
        if hasattr(aux_view_layer, 'aovs'):
            object_coords_aov = aux_view_layer.aovs.add()
        else:
            # seems that some versions of blender use this form instead
            object_coords_aov = aux_view_layer.cycles.aovs.add()

        object_coords_aov.name = "ObjectCoordinates"
        aux_view_layer.cycles.use_denoising = False

        # For optical flow, uv, and normals we use the aux view layer
        aux_view_layer.use_pass_vector = optical_flow
        aux_view_layer.use_pass_uv = uv
        aux_view_layer.use_pass_normal = normal  # surface normals
        # We use the default view layer for segmentation, so that we can get
        # anti-aliased crypto-matte
        if bpy.app.version >= (2, 93, 0):
            aux_view_layer.use_pass_cryptomatte_object = segmentation
            if segmentation:
                aux_view_layer.pass_cryptomatte_depth = 2
        else:
            aux_view_layer.cycles.use_pass_crypto_object = segmentation
            if segmentation:
                aux_view_layer.cycles.pass_crypto_depth = 2

    def load_one_character(self, character):
        """Append one character collection; return (collection, skeleton, mesh_list).

        Safe for loading the same character multiple times (Blender renames duplicates).
        """
        character_collection_path = os.path.join(
            self.character_path, character, '{}.blend'.format(character), 'Collection')
        before_objs = set(bpy.data.objects)
        before_colls = set(bpy.data.collections)
        bpy.ops.wm.append(directory=character_collection_path, filename=character)

        new_colls = [c for c in bpy.data.collections if c not in before_colls]
        if new_colls:
            collection = new_colls[0]
        elif character in bpy.data.collections:
            collection = bpy.data.collections[character]
        else:
            # Fallback: collection that gained new objects
            collection = None
            for coll in bpy.data.collections:
                if any(o not in before_objs for o in coll.objects):
                    collection = coll
                    break
        if collection is None:
            raise RuntimeError('Failed to append character collection: {}'.format(character))

        new_objs = [o for o in bpy.data.objects if o not in before_objs]
        skeleton = None
        for obj in new_objs:
            if obj.type == 'ARMATURE':
                skeleton = obj
                break
        if skeleton is None:
            # Prefer armature parented in this collection
            for obj in collection.objects:
                if obj.type == 'ARMATURE':
                    skeleton = obj
                    break
        if skeleton is None:
            raise RuntimeError('No armature found for character {}'.format(character))

        meshes = []
        for obj in collection.objects:
            if (not obj.hide_render and obj.type == 'MESH'
                    and obj.name in bpy.data.objects.keys()):
                meshes.append(obj)
        return collection, skeleton, meshes

    def load_assets(self):
        # load one or more characters
        character_list = os.listdir(self.character_path)
        character_list = [c for c in character_list if os.path.isdir(os.path.join(self.character_path, c))]
        if not character_list and self.use_character is None:
            raise RuntimeError('No characters found under {}'.format(self.character_path))

        n_chars = self.num_characters
        if self.use_character is not None:
            chosen = [self.use_character] * n_chars
        elif len(character_list) >= n_chars:
            chosen = list(np.random.choice(character_list, size=n_chars, replace=False))
        else:
            chosen = list(np.random.choice(character_list, size=n_chars, replace=True))

        # Spread characters on a circle so they do not spawn on top of each other
        # (front-room fit will later scale the whole group into the room).
        spread_r = 1.8 * float(self.scale_factor)
        for ci, character in enumerate(chosen):
            print('Loading character {}/{}: {}'.format(ci + 1, n_chars, character))
            collection, skeleton, meshes = self.load_one_character(character)
            bone_mapping_path = os.path.join(self.character_path, character, 'bone_mapping.json')
            bone_mapping = json.load(open(bone_mapping_path, 'r'))

            # First character still owns legacy attributes used elsewhere.
            if ci == 0:
                self.character = collection
                self.skeleton = skeleton
                self.character_name = character

            self.characters.append(collection)
            self.skeletons.append(skeleton)
            self.character_names.append(character)
            self.character_mesh_groups.append(meshes)
            for obj in meshes:
                self.assets_set.append(obj)

            self.retarget_smplx2skeleton(
                bone_mapping, skeleton=skeleton, character_meshes=meshes,
                set_frame_end=(ci == 0))

            bpy.ops.object.select_all(action='DESELECT')
            for obj in collection.objects:
                obj.select_set(True)
            bpy.ops.transform.resize(
                value=(self.scale_factor * 1.2, self.scale_factor * 1.2, self.scale_factor * 1.2),
                orient_type='GLOBAL',
                orient_matrix=((1, 0, 0), (0, 1, 0), (0, 0, 1)), orient_matrix_type='GLOBAL',
                mirror=False, use_proportional_edit=False, proportional_edit_falloff='SMOOTH',
                proportional_size=1, use_proportional_connected=False,
                use_proportional_projected=False)

            # Offset on the ground plane (keep Z).
            ang = 2.0 * np.pi * ci / float(n_chars)
            ox = spread_r * float(np.cos(ang))
            oy = spread_r * float(np.sin(ang))
            skeleton.location.x += ox
            skeleton.location.y += oy
            bpy.context.view_layer.update()
            print('Character {!r} placed at offset ({:.2f}, {:.2f})'.format(character, ox, oy))

        # add objects
        GSO_assets = os.listdir(self.GSO_path)
        GSO_assets = [os.path.join(self.GSO_path, asset) for asset in GSO_assets]
        GSO_assets = [asset for asset in GSO_assets if os.path.isdir(asset)]
        GSO_assets_path = np.random.choice(GSO_assets, size=self.num_assets // 2, replace=False)
        print(GSO_assets_path, self.GSO_path)

        partnet_assets = os.listdir(self.partnet_path)
        partnet_assets = [os.path.join(self.partnet_path, asset) for asset in partnet_assets]
        partnet_assets = [asset for asset in partnet_assets if os.path.isdir(asset) and len(os.listdir(os.path.join(asset, 'objs'))) < 15]
        partnet_assets = np.random.choice(partnet_assets, size=self.num_assets - len(GSO_assets_path), replace=False)

        # generating location lists for assets, and remove the center area
        location_list = np.random.uniform(np.array([-2.5, -2.5, 0.8]), np.array([-1, -1, 2]), size=(self.num_assets * 50, 3)) * self.scale_factor
        location_list = location_list * np.sign(np.random.uniform(-1, 1, size=(self.num_assets * 50, 3)))
        location_list[:, 2] = np.abs(location_list[:, 2])
        location_list = self.farthest_point_sampling(location_list, self.num_assets + 1)
        for i, asset_path in enumerate(GSO_assets_path):
            bpy.ops.import_scene.obj(filepath=os.path.join(asset_path, 'meshes', 'model.obj'))
            imported_object = bpy.context.selected_objects[0]
            self.assets_set.append(imported_object)
            self.load_asset_texture(imported_object, mat_name=imported_object.data.name+'mat',
                                    texture_path=os.path.join(asset_path, 'materials', 'textures', 'texture.png'))
            bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
            # randomize location and translation
            imported_object.location = location_list[i]
            imported_object.rotation_euler = (np.random.uniform(0, 2*np.pi), np.random.uniform(0, 2*np.pi), np.random.uniform(0, 2*np.pi))

            # set scale
            dimension = np.max(imported_object.dimensions)
            scale = np.random.uniform(1, 6) * self.scale_factor
            if scale * dimension > 0.8 * self.scale_factor:         # max 0.8m
                scale = 0.8 * self.scale_factor / dimension
            elif scale * dimension < 0.1 * self.scale_factor:
                scale = 0.1 * self.scale_factor / dimension
            imported_object.scale = (scale, scale, scale)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)


            # set obj active
            bpy.context.view_layer.objects.active = imported_object
            # add rigid body
            bpy.ops.rigidbody.object_add()
            imported_object.rigid_body.type = 'ACTIVE'
            # imported_object.rigid_body.collision_shape = 'MESH'
            imported_object.rigid_body.collision_shape = 'CONVEX_HULL'

            imported_object.rigid_body.mass = 0.5 * scale / self.scale_factor
            # bpy.ops.object.modifier_add(type='COLLISION')
        print('GSO assets loaded')
        print('loading partnet assets')
        print(partnet_assets)
        for j, obj_path in enumerate(partnet_assets):
            parts = os.listdir(os.path.join(obj_path, 'objs'))
            part_objs = []
            for p in parts:
                if not 'obj' in p:
                    continue
                bpy.ops.import_scene.obj(filepath=os.path.join(obj_path, 'objs', p))
                imported_object = bpy.context.selected_objects[0]
                part_objs.append(imported_object)

                # unwrap obj
                bpy.ops.object.select_all(action='DESELECT')
                imported_object.select_set(True)
                bpy.context.view_layer.objects.active = imported_object
                bpy.ops.object.mode_set(mode='EDIT')
                bpy.ops.mesh.select_all(action='SELECT')
                # smart uv project the entire object
                bpy.ops.uv.smart_project(angle_limit=66, island_margin=0.02)
                # finish the edit mode
                bpy.ops.mesh.select_all(action='DESELECT')
                bpy.ops.object.mode_set(mode='OBJECT')

                # load random texture from gso
                gso_random_index = np.random.choice(range(len(GSO_assets)))
                self.load_asset_texture(imported_object, mat_name=imported_object.data.name+'mat',
                                        texture_path=os.path.join(GSO_assets[gso_random_index], 'materials', 'textures', 'texture.png'))
            # merge parts into one obj
            bpy.ops.object.select_all(action='DESELECT')
            for part in part_objs:
                part.select_set(True)
            bpy.ops.object.join()
            imported_object = bpy.context.selected_objects[0]
            # randomize location and translation
            imported_object.location = location_list[len(GSO_assets_path) + j]
            imported_object.rotation_euler = (np.random.uniform(0, 2*np.pi), np.random.uniform(0, 2*np.pi), np.random.uniform(0, 2*np.pi))
            # random scale
            dimension = np.max(imported_object.dimensions)
            scale = np.random.uniform(1, 6) * self.scale_factor
            if scale * dimension > 0.8 * self.scale_factor:
                scale = 0.8 * self.scale_factor / dimension
            elif scale * dimension < 0.1 * self.scale_factor:
                scale = 0.1 * self.scale_factor / dimension
            imported_object.scale = (scale, scale, scale)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')

            # set obj active
            bpy.context.view_layer.objects.active = imported_object
            # add rigid body
            bpy.ops.rigidbody.object_add()
            imported_object.rigid_body.type = 'ACTIVE'
            imported_object.rigid_body.collision_shape = 'CONVEX_HULL'
            imported_object.rigid_body.mass = 1 * scale / self.scale_factor
            self.assets_set.append(imported_object)

        # add force
        if self.add_force:
            for i in range(self.force_num):
                dxyz = np.random.uniform(-4, 4, size=3) * self.scale_factor
                dxyz[2] = -abs(dxyz[2]) * 5
                bpy.ops.object.empty_add(type='PLAIN_AXES', location=dxyz)
                obj_axis = bpy.context.selected_objects[0]
                self.gso_force.append(obj_axis)
                # add force filed to axis
                bpy.ops.object.forcefield_toggle()
                bpy.context.object.field.shape = 'POINT'
                bpy.context.object.field.type = 'FORCE'
                # set min and max range
                bpy.context.object.field.use_min_distance = True
                bpy.context.object.field.use_max_distance = True
                bpy.context.object.field.distance_max = 1000
                bpy.context.object.field.strength = np.random.uniform(1000, 200)
        print('len of assets_set:', len(self.assets_set))
        print('len of forces:', len(self.gso_force))

    @staticmethod
    def farthest_point_sampling(p, K):
        """
        greedy farthest point sampling
        p: point cloud
        K: number of points to sample
        """

        farthest_point = np.zeros((K, 3))
        max_idx = np.random.randint(0, p.shape[0] -1)
        farthest_point[0] = p[max_idx]
        for i in range(1, K):
            pairwise_distance = np.linalg.norm(p[:, None, :] - farthest_point[None, :i, :], axis=2)
            distance = np.min(pairwise_distance, axis=1, keepdims=True)
            max_idx = np.argmax(distance)
            farthest_point[i] = p[max_idx]
        return farthest_point

    # --- 3D-FRONT room shell -------------------------------------------------
    _FRONT_FURNITURE_PREFIXES = (
        'Bed_', 'Cabinet', 'Lighting', 'Sofa', 'Table', 'Chair', 'Shelf',
        'Others_', 'TV', 'Plant', 'Appliance', 'Bath', 'Toilet', 'Guest',
        'Children', 'Wine', 'Pier', 'Dressing', 'Nightstand', 'Desk',
        'Bookcase', 'Wardrobe', 'Carpet', 'Curtain', 'Picture', 'Mirror',
        'Kitchen', 'Washer', 'Refrigerator', 'Coffee', 'Lamp',
    )

    @classmethod
    def _is_front_furniture_name(cls, name: str) -> bool:
        base = name.split('.')[0]
        return any(base.startswith(p) for p in cls._FRONT_FURNITURE_PREFIXES)

    @staticmethod
    def _world_bbox_minmax(objects):
        """Axis-aligned world bbox (mins, maxs) as float64 arrays of shape (3,)."""
        mins = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
        maxs = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
        n = 0
        for obj in objects:
            if obj is None or obj.type not in {'MESH', 'EMPTY', 'ARMATURE', 'LIGHT', 'CAMERA'}:
                continue
            if obj.type == 'MESH' and len(obj.data.vertices) == 0:
                continue
            for corner in obj.bound_box:
                w = obj.matrix_world @ mathutils.Vector(corner)
                mins = np.minimum(mins, np.array([w.x, w.y, w.z], dtype=np.float64))
                maxs = np.maximum(maxs, np.array([w.x, w.y, w.z], dtype=np.float64))
                n += 1
        if n == 0:
            return None, None
        return mins, maxs

    def list_front_room_glbs(self, front_scene_root: str):
        """Return list of ``*_full.glb`` paths under 3D-FRONT-TEST-SCENE."""
        root = os.path.abspath(front_scene_root)
        if not os.path.isdir(root):
            return []
        out = []
        for sid in os.listdir(root):
            sp = os.path.join(root, sid)
            if not os.path.isdir(sp):
                continue
            for fn in os.listdir(sp):
                if fn.endswith('_full.glb'):
                    out.append(os.path.join(sp, fn))
        return out

    def load_front_room_shell(self, glb_path: str):
        """Import a ``*_full.glb`` and keep only non-furniture room shell meshes."""
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=glb_path)
        imported = [o for o in bpy.data.objects if o not in before]

        room_meshes = []
        to_delete = []
        for obj in imported:
            if obj.type != 'MESH':
                # Keep empties/armatures only if needed; drop helpers from glTF.
                to_delete.append(obj)
                continue
            if self._is_front_furniture_name(obj.name):
                to_delete.append(obj)
            else:
                room_meshes.append(obj)

        if to_delete:
            bpy.ops.object.select_all(action='DESELECT')
            for obj in to_delete:
                obj.select_set(True)
            bpy.ops.object.delete()

        if not room_meshes:
            print('WARNING: no room shell meshes in', glb_path)
            return None, []

        root = bpy.data.objects.new('FrontRoomRoot', None)
        bpy.context.scene.collection.objects.link(root)
        for obj in room_meshes:
            mw = obj.matrix_world.copy()
            obj.parent = root
            obj.matrix_world = mw
            # Passive collider if rigid world already exists.
            try:
                if bpy.context.scene.rigidbody_world is not None and obj.rigid_body is None:
                    bpy.context.view_layer.objects.active = obj
                    bpy.ops.object.select_all(action='DESELECT')
                    obj.select_set(True)
                    bpy.ops.rigidbody.object_add()
                    obj.rigid_body.type = 'PASSIVE'
                    obj.rigid_body.collision_shape = 'MESH'
                    obj.select_set(False)
            except Exception as e:
                print('WARNING: could not add rigid body to room mesh', obj.name, e)

        print('Loaded front room shell from', glb_path,
              'meshes:', [m.name for m in room_meshes])
        return root, room_meshes

    def align_front_room_floor_to_plane(self, root, room_meshes, plane_z: float = 0.0):
        """Translate room so its bottom (floor) sits at ``plane_z``."""
        mins, maxs = self._world_bbox_minmax(room_meshes)
        if mins is None:
            return
        floor_z = float(mins[2])
        dz = plane_z - floor_z
        root.location.z += dz
        bpy.context.view_layer.update()
        print('Aligned front room floor: {:.4f} → {:.4f} (dz={:.4f})'.format(
            floor_z, plane_z, dz))

    def _content_objects_for_fit(self):
        """Character / assets / lights / forces to scale into the room (not Plane/room)."""
        objs = []
        for obj in self.assets_set:
            if obj is not None:
                objs.append(obj)
        for skel in getattr(self, 'skeletons', None) or []:
            if skel is not None and skel not in objs:
                objs.append(skel)
        if getattr(self, 'skeleton', None) is not None and self.skeleton not in objs:
            objs.append(self.skeleton)
        for coll in getattr(self, 'characters', None) or []:
            if coll is None:
                continue
            for obj in coll.objects:
                if obj not in objs:
                    objs.append(obj)
        if getattr(self, 'character', None) is not None:
            for obj in self.character.objects:
                if obj not in objs:
                    objs.append(obj)
        if getattr(self, 'light', None) is not None:
            objs.append(self.light)
        for obj in getattr(self, 'gso_force', []) or []:
            objs.append(obj)
        if getattr(self, 'camera', None) is not None:
            objs.append(self.camera)
        return objs

    def fit_scene_into_front_room(self, root, room_meshes, margin: float = 0.85):
        """Uniformly scale+translate human/assets/camera/lights into the room shell.

        Uses a multi-frame content bbox so the character's animated motion also fits.
        Also scales ``self.scale_factor`` / ``cam_loc`` / ``cam_lookat`` so later
        ``bake_camera`` deltas stay consistent. The room itself is left fixed in world.
        """
        bpy.context.view_layer.update()
        room_mins, room_maxs = self._world_bbox_minmax(room_meshes)
        if room_mins is None:
            return

        content = self._content_objects_for_fit()
        # Cover the full character / asset animation, not only the current frame.
        f0 = bpy.context.scene.frame_start
        f1 = bpy.context.scene.frame_end
        step = max(1, (f1 - f0) // 40)
        c_mins = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
        c_maxs = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
        for f in range(f0, f1 + 1, step):
            bpy.context.scene.frame_set(f)
            bpy.context.view_layer.update()
            mins_f, maxs_f = self._world_bbox_minmax(content)
            if mins_f is None:
                continue
            c_mins = np.minimum(c_mins, mins_f)
            c_maxs = np.maximum(c_maxs, maxs_f)
        bpy.context.scene.frame_set(f0)
        bpy.context.view_layer.update()
        if not np.isfinite(c_mins).all():
            return

        for p in (np.array(self.cam_loc, dtype=np.float64),
                  np.array(self.cam_lookat, dtype=np.float64)):
            c_mins = np.minimum(c_mins, p)
            c_maxs = np.maximum(c_maxs, p)
        # Horizontal pad reserved for in-room camera roaming (still clamped later).
        pad = 0.5 * float(self.scale_factor)
        c_mins[0] -= pad
        c_mins[1] -= pad
        c_maxs[0] += pad
        c_maxs[1] += pad

        room_size = np.maximum(room_maxs - room_mins, 1e-3)
        content_size = np.maximum(c_maxs - c_mins, 1e-3)
        fit = float(np.min(room_size / content_size) * margin)
        if not np.isfinite(fit) or fit <= 0:
            print('WARNING: invalid front-room fit scale', fit)
            return

        content_center = 0.5 * (c_mins + c_maxs)
        room_center = 0.5 * (room_mins + room_maxs)
        room_floor_z = float(room_mins[2])

        print('Fitting scene into front room: scale={:.4f} '
              'content_size={} room_size={}'.format(
                  fit, np.round(content_size, 3).tolist(), np.round(room_size, 3).tolist()))

        originals = {}
        for obj in content:
            originals[obj.name] = {
                'wloc': np.array(obj.matrix_world.translation, dtype=np.float64),
                'scale': np.array(obj.scale, dtype=np.float64).copy(),
                'parent': obj.parent,
            }

        def map_world_point(p):
            p = np.asarray(p, dtype=np.float64)
            xy = room_center[:2] + (p[:2] - content_center[:2]) * fit
            z = room_floor_z + (p[2] - c_mins[2]) * fit + 0.02
            return mathutils.Vector((float(xy[0]), float(xy[1]), float(z)))

        for obj in content:
            info = originals[obj.name]
            if info['parent'] is not None:
                continue
            obj.location = map_world_point(info['wloc'])
            # Never scale cameras: non-1 camera scale makes matrix_world.inverted()
            # a non-rigid RT and breaks multi-frame back-projection alignment.
            if obj.type == 'CAMERA':
                obj.scale = mathutils.Vector((1.0, 1.0, 1.0))
            else:
                obj.scale = mathutils.Vector(info['scale'] * fit)

        # Extra safety: perspective + ERP cameras must stay unit scale.
        for cam_obj in (self.camera, getattr(self, 'camera_erp', None)):
            if cam_obj is not None:
                cam_obj.scale = mathutils.Vector((1.0, 1.0, 1.0))

        self.cam_loc = map_world_point(self.cam_loc)
        self.cam_lookat = map_world_point(self.cam_lookat)
        self.set_cam(self.cam_loc, self.cam_lookat)
        self.scale_factor = float(self.scale_factor) * fit
        bpy.context.scene.gravity = mathutils.Vector(bpy.context.scene.gravity) * fit

        if getattr(self, 'light', None) is not None and self.light.data is not None:
            self.light.data.energy = float(self.light.data.energy) * (fit ** 2)

        for cam_obj in (self.camera, getattr(self, 'camera_erp', None)):
            if cam_obj is not None and cam_obj.data is not None:
                cam_obj.data.clip_end = max(float(cam_obj.data.clip_end), 500.0)

        bpy.context.view_layer.update()
        print('Front-room fit done. New scale_factor={:.4f} cam_loc={} cam_scale={}'.format(
            self.scale_factor,
            tuple(round(x, 3) for x in self.cam_loc),
            tuple(self.camera.scale) if self.camera is not None else None))

    def store_front_room_bounds(self, room_meshes, inset_ratio: float = 0.08):
        """Cache a slightly inset world AABB of the room for motion clamping."""
        mins, maxs = self._world_bbox_minmax(room_meshes)
        if mins is None:
            self.front_room_bounds = None
            return
        size = np.maximum(maxs - mins, 1e-3)
        inset = size * float(inset_ratio)
        # Keep a little headroom above the floor.
        mins = mins + inset
        maxs = maxs - inset
        if mins[2] >= maxs[2]:
            mid = 0.5 * (mins[2] + maxs[2])
            mins[2], maxs[2] = mid - 0.05, mid + 0.05
        self.front_room_bounds = (mins.astype(np.float64), maxs.astype(np.float64))
        print('Front room clamp bounds:',
              np.round(self.front_room_bounds[0], 3).tolist(),
              np.round(self.front_room_bounds[1], 3).tolist())

    def lock_front_room_static(self, root, room_meshes):
        """Ensure the room shell stays fixed in world (no animation / parenting drift)."""
        objs = [root] + list(room_meshes)
        for obj in objs:
            if obj is None:
                continue
            if obj.animation_data is not None:
                obj.animation_data_clear()
            obj.parent = None if obj == root else root
            if obj != root:
                # Keep world pose after re-parent edge cases.
                pass
            obj.lock_location = (True, True, True)
            obj.lock_rotation = (True, True, True)
            obj.lock_scale = (True, True, True)
        # Re-parent meshes under root with world matrix preserved (root stays unparented).
        if root is not None:
            root.parent = None
            for obj in room_meshes:
                mw = obj.matrix_world.copy()
                obj.parent = root
                obj.matrix_world = mw
                obj.lock_location = (True, True, True)
                obj.lock_rotation = (True, True, True)
                obj.lock_scale = (True, True, True)
        bpy.context.view_layer.update()
        print('Front room locked as static world geometry')

    def clamp_to_front_room(self, point, reflect_sign=None):
        """Clamp a world point into ``front_room_bounds``; optionally flip bounce signs."""
        if self.front_room_bounds is None:
            return mathutils.Vector(point), reflect_sign
        mins, maxs = self.front_room_bounds
        p = np.array([point[0], point[1], point[2]], dtype=np.float64)
        if reflect_sign is None:
            reflect_sign = np.ones(3, dtype=np.float64)
        else:
            reflect_sign = np.array(reflect_sign, dtype=np.float64).reshape(3).copy()
        for i in range(3):
            if p[i] < mins[i]:
                p[i] = mins[i]
                reflect_sign[i] *= -1
            elif p[i] > maxs[i]:
                p[i] = maxs[i]
                reflect_sign[i] *= -1
        return mathutils.Vector((float(p[0]), float(p[1]), float(p[2]))), reflect_sign

    def add_random_front_room(self):
        """Pick a random 3D-FRONT room shell, align floor to Plane, fit scene inside."""
        if not self.front_scene_root:
            return
        glbs = self.list_front_room_glbs(self.front_scene_root)
        if not glbs:
            print('WARNING: no *_full.glb under', self.front_scene_root)
            return

        glb_path = np.random.choice(glbs)
        self.front_room_source = glb_path
        print('Adding front room:', glb_path)

        root, room_meshes = self.load_front_room_shell(glb_path)
        if root is None:
            return
        self.front_room_root = root
        self.front_room_objs = room_meshes

        plane = bpy.data.objects.get('Plane')
        plane_z = float(plane.matrix_world.translation.z) if plane is not None else 0.0
        self.align_front_room_floor_to_plane(root, room_meshes, plane_z=plane_z)

        # Refresh world matrices of room children after root translate.
        bpy.context.view_layer.update()
        self.fit_scene_into_front_room(root, room_meshes, margin=0.80)
        self.lock_front_room_static(root, room_meshes)
        bpy.context.view_layer.update()
        self.store_front_room_bounds(room_meshes, inset_ratio=0.08)

        # Keep Plane visible; nudge it slightly downward to avoid z-fighting with the
        # room floor. Content is placed on the room shell floor (higher), not on Plane.
        if plane is not None:
            plane.hide_render = False
            plane.location.z = float(plane.location.z) - 0.01
            bpy.context.view_layer.update()
            print('Plane kept visible, shifted down by 0.01 (room floor is the contact surface)')

        self.apply_front_room_textures(room_meshes)
        self.boost_front_room_lighting(room_meshes)

    def boost_front_room_lighting(self, room_meshes, grid_n: int = 2):
        """Brighten an enclosed front-room by repositioning / adding ceiling lights.

        Does **not** make the ceiling material emissive (that overexposes easily).
        Instead:
          1. Move the main Area light under the ceiling, enlarge it, raise energy floor.
          2. Spawn a small grid of soft Area lights under the ceiling for even fill.
        """
        mins, maxs = self._world_bbox_minmax(room_meshes)
        if mins is None:
            return

        size_xy = np.maximum(maxs[:2] - mins[:2], 1e-3)
        height = float(max(maxs[2] - mins[2], 1e-3))
        cx = 0.5 * (mins[0] + maxs[0])
        cy = 0.5 * (mins[1] + maxs[1])
        # Slightly below the ceiling so lights shine down into the room.
        cz = float(maxs[2]) - 0.05 * height
        area_scale = max(float(np.prod(size_xy)) / 4.0, 1.0)

        def _parent_to_room(obj):
            if getattr(self, 'front_room_root', None) is None:
                return
            mw = obj.matrix_world.copy()
            obj.parent = self.front_room_root
            obj.matrix_world = mw

        # --- main Area light ---
        if getattr(self, 'light', None) is not None and self.light.data is not None:
            self.light.location = mathutils.Vector((float(cx), float(cy), float(cz)))
            self.light.rotation_euler = mathutils.Euler((0.0, 0.0, 0.0), 'XYZ')
            # Softer floor than before — rooms were coming out a bit bright.
            min_energy = 35.0 * area_scale
            self.light.data.energy = max(float(self.light.data.energy), min_energy)
            # Cap light panel to ≤10% of room floor area (keep room aspect ratio):
            # (k*W)*(k*H) = 0.1*W*H  →  k = sqrt(0.1).
            k = float(np.sqrt(0.10))
            main_w = float(size_xy[0] * k)
            main_h = float(size_xy[1] * k)
            try:
                self.light.data.shape = 'RECTANGLE'
                self.light.data.size = main_w
                self.light.data.size_y = main_h
            except Exception:
                self.light.data.size = float(max(main_w, main_h))
            _parent_to_room(self.light)
            print('Front-room Area light → energy={:.1f} size=({:.2f},{:.2f}) '
                  '(~{:.0f}% room area)'.format(
                      self.light.data.energy, main_w, main_h, 100.0 * k * k))

        # --- grid of soft fill lights under the ceiling ---
        # 2x2 by default; inset from walls so lights stay inside the room volume.
        n = max(int(grid_n), 1)
        inset = 0.18
        xs = np.linspace(mins[0] + inset * size_xy[0], maxs[0] - inset * size_xy[0], n)
        ys = np.linspace(mins[1] + inset * size_xy[1], maxs[1] - inset * size_xy[1], n)
        cell_w = float(size_xy[0] * (1.0 - 2 * inset) / max(n, 1))
        cell_h = float(size_xy[1] * (1.0 - 2 * inset) / max(n, 1))
        # Split a modest budget across grid cells.
        fill_energy = (15.0 * area_scale) / float(n * n)
        # Each fill panel ~ half a cell, still small overall.
        fill_w = max(cell_w * 0.35, 0.1)
        fill_h = max(cell_h * 0.35, 0.1)

        self.front_room_fill_lights = []
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                bpy.ops.object.light_add(
                    type='AREA',
                    align='WORLD',
                    location=mathutils.Vector((float(x), float(y), float(cz))),
                )
                fill = bpy.context.object
                fill.name = 'RoomCeilFill_{}_{}'.format(i, j)
                fill.data.energy = float(fill_energy)
                try:
                    fill.data.shape = 'RECTANGLE'
                    fill.data.size = fill_w
                    fill.data.size_y = fill_h
                except Exception:
                    fill.data.size = max(fill_w, fill_h)
                fill.rotation_euler = mathutils.Euler((0.0, 0.0, 0.0), 'XYZ')
                _parent_to_room(fill)
                self.front_room_fill_lights.append(fill)

        print('Added {} ceiling-grid Area lights (each energy≈{:.1f})'.format(
            n * n, fill_energy))

    def load_background_hdr(self, background_hdr_path):
        world = bpy.context.scene.world

        img = bpy.data.images.load(background_hdr_path)
        node_env = world.node_tree.nodes['Environment Texture']
        node_env.image = img
        # Do not project HDRI onto the ground Plane. Also hide the HDRI lower
        # hemisphere for camera rays so buildings/terrain in the panorama are
        # not visible past the Plane edge as a "folded" horizon.
        self.mask_world_hdri_lower_hemisphere()

    def mask_world_hdri_lower_hemisphere(self):
        """For camera rays, replace HDRI samples below the horizon with a flat color.

        Lighting / reflections still use the full HDRI. This removes the seam where
        a finite Plane ends and the env-map ground (with buildings) would otherwise
        appear bent along the horizon.
        """
        world = bpy.context.scene.world
        if world is None or not world.use_nodes:
            return
        nt = world.node_tree
        nodes, links = nt.nodes, nt.links

        env = nodes.get('Environment Texture')
        bg = nodes.get('Background')
        if env is None or bg is None:
            return

        # Already patched?
        if nodes.get('MixEnvCamera') is not None:
            return

        # Disconnect previous Color → Background link(s).
        for link in list(links):
            if link.to_node == bg and link.to_socket == bg.inputs['Color']:
                links.remove(link)

        vec_from = None
        for link in links:
            if link.to_node == env and link.to_socket == env.inputs['Vector']:
                vec_from = link.from_socket
                break

        light_path = nodes.new('ShaderNodeLightPath')
        light_path.name = 'LightPathSkyMask'
        light_path.location = (400, 400)

        sep = nodes.new('ShaderNodeSeparateXYZ')
        sep.name = 'EnvDirSeparate'
        sep.location = (200, 200)
        if vec_from is not None:
            links.new(vec_from, sep.inputs['Vector'])

        # Z is up in Blender world/env space: keep HDRI for sky (Z > threshold).
        math_gt = nodes.new('ShaderNodeMath')
        math_gt.name = 'EnvZGreaterThan'
        math_gt.operation = 'GREATER_THAN'
        math_gt.inputs[1].default_value = -0.02
        math_gt.location = (400, 200)
        links.new(sep.outputs['Z'], math_gt.inputs[0])

        mix_elev = nodes.new('ShaderNodeMixRGB')
        mix_elev.name = 'MixEnvElevation'
        mix_elev.location = (600, 100)
        # Below horizon: neutral haze (not HDRI ground/buildings).
        mix_elev.inputs['Color1'].default_value = (0.62, 0.68, 0.75, 1.0)
        links.new(math_gt.outputs['Value'], mix_elev.inputs['Fac'])
        links.new(env.outputs['Color'], mix_elev.inputs['Color2'])

        mix_cam = nodes.new('ShaderNodeMixRGB')
        mix_cam.name = 'MixEnvCamera'
        mix_cam.location = (820, 50)
        # Non-camera (lighting): full HDRI; camera: elevation-masked.
        links.new(light_path.outputs['Is Camera Ray'], mix_cam.inputs['Fac'])
        links.new(env.outputs['Color'], mix_cam.inputs['Color1'])
        links.new(mix_elev.outputs['Color'], mix_cam.inputs['Color2'])
        links.new(mix_cam.outputs['Color'], bg.inputs['Color'])
        print('World HDRI: masked lower hemisphere for camera rays')

    def enlarge_ground_plane(self, half_extent=25000.0):
        """Grow the ground Plane so camera / ERP views do not see past its edges."""
        plane = bpy.data.objects.get('Plane')
        if plane is None:
            return

        cur_half = max(float(plane.dimensions.x), float(plane.dimensions.y)) * 0.5
        if cur_half <= 1e-6:
            return
        if cur_half >= half_extent * 0.9:
            print('Ground plane already large: half_extent≈{:.1f}'.format(cur_half))
        else:
            s = half_extent / cur_half
            print('Enlarging ground Plane: half {:.1f} → {:.1f} ({:.1f}x)'.format(
                cur_half, half_extent, s))
            plane.scale = (plane.scale[0] * s, plane.scale[1] * s, plane.scale[2])
            bpy.ops.object.select_all(action='DESELECT')
            plane.select_set(True)
            bpy.context.view_layer.objects.active = plane
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

        # Far clip must cover the enlarged plane (else Cycles clips it and HDRI shows).
        clip_end = max(float(half_extent) * 4.0, 100000.0)
        for cam_obj in (self.camera, getattr(self, 'camera_erp', None)):
            if cam_obj is not None and cam_obj.data is not None:
                cam_obj.data.clip_end = max(float(cam_obj.data.clip_end), clip_end)
        print('Camera clip_end →', clip_end)

    @staticmethod
    def _find_texture_map(tex_dir, keywords):
        """Return first file in tex_dir whose name contains any keyword (case-insensitive)."""
        files = sorted(os.listdir(tex_dir))
        for kw in keywords:
            for f in files:
                if kw in f.lower():
                    return os.path.join(tex_dir, f)
        return None

    def list_floor_texture_dirs(self, floor_texture_path):
        """Folders under floor_texture_path that contain a textures/ subdir with a diffuse map."""
        root = os.path.abspath(floor_texture_path)
        if not os.path.isdir(root):
            return []
        candidates = []
        for name in sorted(os.listdir(root)):
            folder = os.path.join(root, name)
            tex_dir = os.path.join(folder, 'textures')
            if not os.path.isdir(tex_dir):
                continue
            if self._find_texture_map(tex_dir, ['diff', 'albedo', 'col', 'color', 'basecolor']) is None:
                continue
            candidates.append(folder)
        return candidates

    def list_blend_texture_files(self, texture_root):
        """Return ``*.blend`` material files under ``texture_root/*/``."""
        root = os.path.abspath(texture_root) if texture_root else ''
        if not root or not os.path.isdir(root):
            return []
        out = []
        for name in sorted(os.listdir(root)):
            folder = os.path.join(root, name)
            if not os.path.isdir(folder):
                continue
            for fn in sorted(os.listdir(folder)):
                if fn.lower().endswith('.blend'):
                    out.append(os.path.join(folder, fn))
        return out

    @staticmethod
    def _resolve_readable_blend(blend_path):
        """Return a path Blender can open (gunzip if the file is gzip-wrapped)."""
        import gzip
        import tempfile
        blend_path = os.path.abspath(blend_path)
        with open(blend_path, 'rb') as f:
            magic = f.read(2)
        if magic != b'\x1f\x8b':
            return blend_path, None
        # Some downloads are gzip-compressed .blend files.
        tmp = tempfile.NamedTemporaryFile(suffix='.blend', delete=False)
        tmp_path = tmp.name
        tmp.close()
        with gzip.open(blend_path, 'rb') as src, open(tmp_path, 'wb') as dst:
            dst.write(src.read())
        return tmp_path, tmp_path

    def append_material_from_blend(self, blend_path, mat_name_prefix='RoomMat'):
        """Append the first material from a .blend (packed images included)."""
        original = os.path.abspath(blend_path)
        readable, tmp_path = self._resolve_readable_blend(original)
        try:
            with bpy.data.libraries.load(readable, link=False) as (data_from, data_to):
                if not data_from.materials:
                    return None
                data_to.materials = [data_from.materials[0]]
            mat = data_to.materials[0]
            if mat is None:
                return None
            base = os.path.splitext(os.path.basename(original))[0]
            mat.name = '{}_{}'.format(mat_name_prefix, base)[:60]
            return mat
        finally:
            if tmp_path and os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def make_random_blend_material(self, texture_root, role: str, tile_bu: float):
        blends = self.list_blend_texture_files(texture_root)
        if not blends:
            print('WARNING: no .blend materials under', texture_root)
            return None
        order = list(blends)
        np.random.shuffle(order)
        last_err = None
        for chosen in order:
            try:
                mat = self.append_material_from_blend(
                    chosen, mat_name_prefix='Room{}'.format(role.title()))
                if mat is None:
                    continue
                self.force_material_object_coords(mat, tile_bu=tile_bu)
                print('Room {} texture: {}'.format(role, chosen))
                return mat
            except Exception as e:
                last_err = e
                print('WARNING: skip unreadable {} blend {}: {}'.format(role, chosen, e))
        print('WARNING: no usable {} blends under {} (last error: {})'.format(
            role, texture_root, last_err))
        return None

    def build_pbr_material_from_tex_dir(self, tex_dir, mat_name, tile_bu, disp_scale=0.05):
        """Build a Principled BSDF material from a PolyHaven-style textures/ folder."""
        diff_path = self._find_texture_map(tex_dir, ['diff', 'albedo', 'col', 'color', 'basecolor'])
        nor_path = self._find_texture_map(tex_dir, ['nor_gl', 'nor', 'normal'])
        rough_path = self._find_texture_map(tex_dir, ['rough'])
        disp_path = self._find_texture_map(tex_dir, ['disp', 'height'])

        if mat_name in bpy.data.materials:
            bpy.data.materials.remove(bpy.data.materials[mat_name])
        mat = bpy.data.materials.new(name=mat_name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        nodes.clear()

        out = nodes.new('ShaderNodeOutputMaterial')
        out.location = (800, 0)
        bsdf = nodes.new('ShaderNodeBsdfPrincipled')
        bsdf.location = (500, 0)
        bsdf.inputs['Specular'].default_value = 0.2

        tex_coord = nodes.new('ShaderNodeTexCoord')
        tex_coord.location = (-900, 0)
        mapping = nodes.new('ShaderNodeMapping')
        mapping.location = (-700, 0)
        s = 1.0 / max(float(tile_bu), 1e-3)
        mapping.inputs['Scale'].default_value = (s, s, s)
        links.new(tex_coord.outputs['Object'], mapping.inputs['Vector'])

        def add_image(path, label, colorspace='sRGB', loc=(0, 0)):
            img = bpy.data.images.load(path)
            img.colorspace_settings.name = colorspace
            node = nodes.new('ShaderNodeTexImage')
            node.location = loc
            node.label = label
            node.image = img
            links.new(mapping.outputs['Vector'], node.inputs['Vector'])
            return node

        if diff_path:
            diff = add_image(diff_path, 'Diffuse', 'sRGB', (-350, 200))
            links.new(diff.outputs['Color'], bsdf.inputs['Base Color'])
        if rough_path:
            rough = add_image(rough_path, 'Roughness', 'Non-Color', (-350, -50))
            links.new(rough.outputs['Color'], bsdf.inputs['Roughness'])
        if nor_path:
            nor = add_image(nor_path, 'Normal', 'Non-Color', (-350, -280))
            nmap = nodes.new('ShaderNodeNormalMap')
            nmap.location = (100, -280)
            links.new(nor.outputs['Color'], nmap.inputs['Color'])
            links.new(nmap.outputs['Normal'], bsdf.inputs['Normal'])

        links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

        if disp_path:
            disp_tex = add_image(disp_path, 'Displacement', 'Non-Color', (-350, -500))
            disp = nodes.new('ShaderNodeDisplacement')
            disp.location = (500, -400)
            disp.inputs['Scale'].default_value = float(disp_scale)
            links.new(disp_tex.outputs['Color'], disp.inputs['Height'])
            links.new(disp.outputs['Displacement'], out.inputs['Displacement'])
            mat.cycles.displacement_method = 'BUMP'

        return mat, s

    @staticmethod
    def force_material_object_coords(mat, tile_bu: float):
        """Rewrite UV-based mapping to Object coords (room shells often have no UVs)."""
        if mat is None or not mat.use_nodes:
            return
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        s = 1.0 / max(float(tile_bu), 1e-3)

        tex_coords = [n for n in nodes if n.type == 'TEX_COORD']
        if not tex_coords:
            tex_coord = nodes.new('ShaderNodeTexCoord')
            tex_coord.location = (-900, 0)
            tex_coords = [tex_coord]
        tex_coord = tex_coords[0]

        mappings = [n for n in nodes if n.type == 'MAPPING']
        if not mappings:
            mapping = nodes.new('ShaderNodeMapping')
            mapping.location = (-700, 0)
            mappings = [mapping]
            for node in nodes:
                if node.type == 'TEX_IMAGE' and node.inputs['Vector'].is_linked:
                    for link in list(node.inputs['Vector'].links):
                        links.remove(link)
                    links.new(mapping.outputs['Vector'], node.inputs['Vector'])

        for mapping in mappings:
            mapping.inputs['Scale'].default_value = (s, s, s)
            # Drop existing vector inputs, feed Object coords.
            for link in list(mapping.inputs['Vector'].links):
                links.remove(link)
            links.new(tex_coord.outputs['Object'], mapping.inputs['Vector'])

        # Any image still on UV without mapping: reconnect via first mapping.
        mapping = mappings[0]
        for node in nodes:
            if node.type != 'TEX_IMAGE':
                continue
            vec_in = node.inputs.get('Vector')
            if vec_in is None:
                continue
            if not vec_in.is_linked:
                links.new(mapping.outputs['Vector'], vec_in)
                continue
            src = vec_in.links[0].from_node
            if src.type == 'TEX_COORD' and vec_in.links[0].from_socket.name == 'UV':
                links.remove(vec_in.links[0])
                links.new(mapping.outputs['Vector'], vec_in)

    def make_random_floor_material(self, floor_texture_path, mat_name, tile_bu, disp_scale):
        candidates = self.list_floor_texture_dirs(floor_texture_path)
        if not candidates:
            print('WARNING: no floor textures under', floor_texture_path)
            return None
        chosen = np.random.choice(candidates)
        tex_dir = os.path.join(chosen, 'textures')
        print('Room/plane floor texture:', chosen)
        mat, _ = self.build_pbr_material_from_tex_dir(
            tex_dir, mat_name, tile_bu=tile_bu, disp_scale=disp_scale)
        return mat

    def apply_front_room_textures(self, room_meshes):
        """Assign floor / wall / ceiling materials on room-shell faces by world normal."""
        if not room_meshes:
            return

        # Room is human-scale after fit; tile ~1.5m in object space.
        room_tile = 1.5
        floor_mat = None
        if self.floor_texture_path:
            floor_mat = self.make_random_floor_material(
                self.floor_texture_path,
                mat_name='RoomFloor_{}'.format(np.random.randint(1e9)),
                tile_bu=room_tile,
                disp_scale=0.02)
        wall_mat = None
        if self.wall_texture_path:
            wall_mat = self.make_random_blend_material(
                self.wall_texture_path, role='wall', tile_bu=room_tile)
        ceil_mat = None
        if self.ceiling_texture_path:
            ceil_mat = self.make_random_blend_material(
                self.ceiling_texture_path, role='ceiling', tile_bu=room_tile)

        # Fallback flat colors if a texture library is missing.
        def _flat(name, color):
            if name in bpy.data.materials:
                return bpy.data.materials[name]
            m = bpy.data.materials.new(name=name)
            m.use_nodes = True
            bsdf = m.node_tree.nodes.get('Principled BSDF')
            if bsdf is not None:
                bsdf.inputs['Base Color'].default_value = (*color, 1.0)
            return m

        if floor_mat is None:
            floor_mat = _flat('RoomFloorFlat', (0.55, 0.55, 0.5))
        if wall_mat is None:
            wall_mat = _flat('RoomWallFlat', (0.85, 0.85, 0.82))
        if ceil_mat is None:
            ceil_mat = _flat('RoomCeilingFlat', (0.92, 0.92, 0.9))

        mins, maxs = self._world_bbox_minmax(room_meshes)
        mid_z = 0.5 * (float(mins[2]) + float(maxs[2])) if mins is not None else 0.0

        for obj in room_meshes:
            if obj is None or obj.type != 'MESH' or obj.data is None:
                continue
            me = obj.data
            # Ensure a clean 3-slot layout: 0=floor, 1=wall, 2=ceiling.
            me.materials.clear()
            me.materials.append(floor_mat)
            me.materials.append(wall_mat)
            me.materials.append(ceil_mat)

            mw = obj.matrix_world
            rot = mw.to_3x3()
            for poly in me.polygons:
                n = (rot @ poly.normal).normalized()
                center = mw @ poly.center
                if abs(n.z) >= 0.7:
                    # Horizontal face: lower half → floor, upper → ceiling
                    # (handles flipped normals on thin slabs).
                    poly.material_index = 0 if center.z <= mid_z else 2
                else:
                    poly.material_index = 1

        print('Applied room shell textures '
              '(floor={!r}, wall={!r}, ceiling={!r})'.format(
                  floor_mat.name, wall_mat.name, ceil_mat.name))

    def apply_random_floor_texture(self, floor_texture_path):
        """Replace Plane material with a random PBR floor from ``data/floor_texture``.

        Materials are built from ``*/textures/*_{diff,nor,rough,disp}_*`` so we do not
        depend on opening newer (zstd) .blend files that Blender 3.3 cannot read.
        Object coordinates keep the pattern world-locked on the static Plane.
        """
        plane = bpy.data.objects.get('Plane')
        if plane is None:
            print('WARNING: no Plane found; skip floor texture')
            return

        # Enlarge first so Object-space tiling matches the final mesh.
        self.enlarge_ground_plane(half_extent=25000.0)

        # Poly Haven floors are ~2m tiles; outdoor scale_factor multiplies world size.
        tile_bu = 2.0 * float(self.scale_factor)
        mat = self.make_random_floor_material(
            floor_texture_path,
            mat_name='GroundPlaneFloor',
            tile_bu=tile_bu,
            disp_scale=0.05 * float(self.scale_factor))
        if mat is None:
            return

        plane.data.materials.clear()
        plane.data.materials.append(mat)
        plane.is_shadow_catcher = False
        print('Floor material ready:', mat.name)
    def load_asset_texture(self, obj, mat_name, texture_path, normal_path=None, roughness_path=None):
        mat = bpy.data.materials.new(name=mat_name)

        mat.use_nodes = True

        mat_nodes = mat.node_tree.nodes
        mat_links = mat.node_tree.links

        img_tex_node = mat_nodes.new(type='ShaderNodeTexImage')
        img_tex_node.image = bpy.data.images.load(texture_path)

        mat_links.new(img_tex_node.outputs['Color'], mat_nodes['Principled BSDF'].inputs['Base Color'])

        if normal_path:
            diffuse_tex_node = mat_nodes.new(type='ShaderNodeTexImage')
            diffuse_tex_node.image = bpy.data.images.load(normal_path)
            img_name = diffuse_tex_node.image.name
            bpy.data.images[img_name].colorspace_settings.name = 'Raw'
            mat_links.new(diffuse_tex_node.outputs['Color'], mat_nodes['Principled BSDF'].inputs['Normal'])
        if roughness_path:
            roughness_tex_node = mat_nodes.new(type='ShaderNodeTexImage')
            roughness_tex_node.image = bpy.data.images.load(roughness_path)
            bpy.data.images[roughness_tex_node.image.name].colorspace_settings.name = 'Raw'
            mat_links.new(roughness_tex_node.outputs['Color'], mat_nodes['Principled BSDF'].inputs['Roughness'])

        # clear all materials
        obj.data.materials.clear()

        # assign to 1st material slot
        obj.data.materials.append(mat)

    def set_up_exr_output_node(self):
        bpy.context.scene.use_nodes = True
        tree = bpy.context.scene.node_tree
        links = tree.links

        # set exr output
        default_layers = ("Image", "Depth")
        aux_layers = ("UV", "Normal", "CryptoObject00", "ObjectCoordinates")

        # clear existing nodes
        for node in tree.nodes:
            tree.nodes.remove(node)

        # the render node has outputs for all the rendered layers
        render_node = tree.nodes.new(type="CompositorNodeRLayers")
        render_node_aux = tree.nodes.new(type="CompositorNodeRLayers")
        render_node_aux.name = "Render Layers Aux"
        render_node_aux.layer = "AuxOutputs"

        # create a new FileOutput node
        out_node = tree.nodes.new(type="CompositorNodeOutputFile")
        # set the format to EXR (multilayer)
        out_node.format.file_format = "OPEN_EXR_MULTILAYER"

        out_node.file_slots.clear()
        for layer_name in default_layers:
            out_node.file_slots.new(layer_name)
            links.new(render_node.outputs.get(layer_name), out_node.inputs.get(layer_name))

        for layer_name in aux_layers:
            out_node.file_slots.new(layer_name)
            links.new(render_node_aux.outputs.get(layer_name), out_node.inputs.get(layer_name))

        # manually convert to RGBA. See:
        # https://blender.stackexchange.com/questions/175621/incorrect-vector-pass-output-no-alpha-zero-values/175646#175646
        split_rgba = tree.nodes.new(type="CompositorNodeSepRGBA")
        combine_rgba = tree.nodes.new(type="CompositorNodeCombRGBA")
        for channel in "RGBA":
            links.new(split_rgba.outputs.get(channel), combine_rgba.inputs.get(channel))
        out_node.file_slots.new("Vector")
        links.new(render_node_aux.outputs.get("Vector"), split_rgba.inputs.get("Image"))
        links.new(combine_rgba.outputs.get("Image"), out_node.inputs.get("Vector"))
        return out_node

    def set_exr_output_path(self, path_prefix: Optional[str]):
        """Set the target path prefix for EXR output.

        The final filename for a frame will be "{path_prefix}{frame_nr:04d}.exr".
        If path_prefix is None then EXR output is disabled.
        """
        if path_prefix is None:
            self.exr_output_node.mute = True
        else:
            self.exr_output_node.mute = False
            self.exr_output_node.base_path = str(path_prefix)

    def set_up_erp_depth_output_node(self):
        """File output for ERP radial depth (Cycles Z = distance to camera origin).

        For Cycles equirectangular cameras the Z pass is the Euclidean distance from
        the camera optical center to the hit point (not planar camera-Z). No addon
        is required.
        """
        tree = bpy.context.scene.node_tree
        links = tree.links

        render_node = None
        for node in tree.nodes:
            if node.type == 'R_LAYERS' and getattr(node, 'layer', None) != 'AuxOutputs':
                # Prefer the default (non-aux) render layers node that has Depth.
                if node.outputs.get('Depth') is not None:
                    render_node = node
                    break
        if render_node is None:
            for node in tree.nodes:
                if node.type == 'R_LAYERS' and node.outputs.get('Depth') is not None:
                    render_node = node
                    break
        if render_node is None:
            print('WARNING: could not find Depth socket for ERP depth output')
            return None

        depth_node = tree.nodes.new(type='CompositorNodeOutputFile')
        depth_node.name = 'ERPDepthOutput'
        depth_node.label = 'ERP Depth'
        depth_node.format.file_format = 'OPEN_EXR'
        depth_node.format.color_depth = '32'
        depth_node.format.color_mode = 'RGB'
        depth_node.file_slots.clear()
        depth_node.file_slots.new('Image')
        # base_path is the directory; slot path is the filename prefix → depth_0001.exr
        depth_node.file_slots[0].path = 'depth_'
        links.new(render_node.outputs.get('Depth'), depth_node.inputs.get('Image'))
        depth_node.mute = True
        return depth_node

    def set_erp_depth_output_path(self, dir_path: Optional[str]):
        """Enable/disable ERP radial-depth OpenEXR output.

        dir_path example: ``.../depths_erp`` → writes ``depths_erp/depth_0001.exr``.
        Cycles Z for equirectangular cameras is Euclidean distance to the optical center.
        """
        if self.erp_depth_output_node is None:
            return
        if dir_path is None:
            self.erp_depth_output_node.mute = True
        else:
            self.erp_depth_output_node.mute = False
            self.erp_depth_output_node.base_path = os.path.join(str(dir_path), '')
            self.erp_depth_output_node.file_slots[0].path = 'depth_'

    def clear_scene(self):
        for k in bpy.data.objects.keys():
            bpy.data.objects[k].select_set(False)

    def apply_num_frames_limit(self):
        """Clamp scene.frame_end so only the first ``num_frames`` frames are used.

        ``num_frames <= 0`` keeps the full sequence. Frame indices are inclusive
        from ``frame_start`` (usually 1), so ``num_frames=300`` → frames 1..300.
        """
        if self.num_frames is None or self.num_frames <= 0:
            return
        start = bpy.context.scene.frame_start
        desired_end = start + int(self.num_frames) - 1
        if bpy.context.scene.frame_end > desired_end:
            print('Limiting frames: {} → {} (num_frames={})'.format(
                bpy.context.scene.frame_end, desired_end, self.num_frames))
            bpy.context.scene.frame_end = desired_end

    def retarget_smplx2skeleton(self, mapping, skeleton=None, character_meshes=None,
                                 set_frame_end: bool = True):
        skeleton = skeleton if skeleton is not None else self.skeleton
        character_meshes = character_meshes if character_meshes is not None else [
            o for o in self.assets_set if o is not None and o.type == 'MESH'
        ]

        # get source motion
        motion_dataset = np.random.choice(self.motion_dataset)
        print('sampling motions from {}/{}'.format(self.motion_path, motion_dataset))
        # find all the npz file in the folder recursively
        motion_files = glob.glob(os.path.join(self.motion_path, motion_dataset, '**/*.npz'), recursive=True)
        motion_files = [f for f in motion_files]
        # filter out too small motion
        motion_files = [f for f in motion_files if os.path.getsize(f) > 1e7]
        motion = np.random.choice(motion_files)
        print('loading motion {}'.format(motion))

        # Preserve timeline length from the first character when loading more.
        saved_frame_end = bpy.context.scene.frame_end

        # load smplx motion using smplx addon
        bpy.ops.object.smplx_add_animation(filepath=motion)
        smplx = bpy.context.selected_objects[0]
        smplx_skeleton = smplx.parent

        # slow down the motion
        speed_scale = self.motion_speed[motion_dataset]
        bpy.context.scene.frame_end = int(bpy.context.scene.frame_end / speed_scale)
        for fcurve in smplx_skeleton.animation_data.action.fcurves:
            for keyframe in fcurve.keyframe_points:
                keyframe.co[0] = keyframe.co[0] / speed_scale

        if set_frame_end:
            self.apply_num_frames_limit()
        else:
            bpy.context.scene.frame_end = saved_frame_end

        bpy.context.scene.rsl_retargeting_armature_source = smplx_skeleton
        bpy.context.scene.rsl_retargeting_armature_target = skeleton
        bpy.ops.rsl.build_bone_list()

        print('mapping skeleton')
        for bone in bpy.context.scene.rsl_retargeting_bone_list:
            if bone.bone_name_source in mapping.keys():
                if mapping[bone.bone_name_source] in skeleton.data.bones.keys():
                    bone.bone_name_target = mapping[bone.bone_name_source]
            else:
                bone.bone_name_target = ''

        # retarget motion
        print('retargeting')
        bpy.ops.rsl.retarget_animation()
        print('retargeting done')

        # delete smplx (and any leftover SMPLX datablocks from prior retargets).
        # Use remove(do_unlink=True): select_set fails if an object is not in the
        # current View Layer (common when loading multiple characters).
        for obj in list(bpy.data.objects):
            if 'SMPLX' in obj.name:
                bpy.data.objects.remove(obj, do_unlink=True)

        # post processing the motion to make it stand on the ground without interpenetration
        bpy.ops.object.select_all(action='DESELECT')
        # find root bone
        root_bone = None
        for bone in skeleton.data.bones:
            if bone.parent is None:
                root_bone = bone
                break
        z_pre = 0
        for f in range(bpy.context.scene.frame_start, bpy.context.scene.frame_end):
            bpy.context.scene.frame_set(f)
            # get min z of this character only
            print('resolve interpenetration: frame {}'.format(f))
            min_z = 0
            for character_part in character_meshes:
                character_part.select_set(True)
                bounding_box = [character_part.matrix_world @ mathutils.Vector(corner) for corner in character_part.bound_box]
                min_z = min(min_z, min([v[2] for v in bounding_box]))
                character_part.select_set(False)
            delta_z = z_pre
            if min_z < 0:
                delta_z = min_z
                z_pre = min_z

            bpy.ops.object.select_all(action='DESELECT')
            skeleton.select_set(True)
            bpy.ops.object.mode_set(mode='POSE')
            root_bone.select = True
            bpy.context.object.data.bones.active = root_bone
            bpy.context.active_pose_bone.location[1] -= delta_z
            # replace keyframe
            bpy.context.active_pose_bone.keyframe_insert(data_path='location', frame=f)
            bpy.ops.object.mode_set(mode='OBJECT')
        skeleton.select_set(False)



    @staticmethod
    def bake_to_keyframes(frame_start, frame_end, step):
        bake = []
        objects = []
        context = bpy.context
        scene = bpy.context.scene
        frame_orig = scene.frame_current
        frames_step = range(frame_start, frame_end + 1, step)
        frames_full = range(frame_start, frame_end + 1)

        # filter objects selection
        for obj in context.selected_objects:
            if not obj.rigid_body or obj.rigid_body.type != 'ACTIVE':
                obj.select_set(False)

        objects = context.selected_objects

        if objects:
            # store transformation data
            # need to start at scene start frame so simulation is run from the beginning
            for f in frames_full:
                scene.frame_set(f)
                print('saving transform data for frame ', f)
                if f in frames_step:
                    mat = {}
                    for i, obj in enumerate(objects):
                        mat[i] = obj.matrix_world.copy()
                    bake.append(mat)

            # apply transformations as keyframes
            for i, f in enumerate(frames_step):
                scene.frame_set(f)
                for j, obj in enumerate(objects):
                    mat = bake[i][j]
                    # Convert world space transform to parent space, so parented objects don't get offset after baking.
                    if obj.parent:
                        mat = obj.matrix_parent_inverse.inverted() @ obj.parent.matrix_world.inverted() @ mat

                    obj.location = mat.to_translation()

                    rot_mode = obj.rotation_mode
                    if rot_mode == 'QUATERNION':
                        q1 = obj.rotation_quaternion
                        q2 = mat.to_quaternion()
                        # make quaternion compatible with the previous one
                        if q1.dot(q2) < 0.0:
                            obj.rotation_quaternion = -q2
                        else:
                            obj.rotation_quaternion = q2
                        obj.keyframe_insert(data_path="rotation_quaternion", frame=f)
                    elif rot_mode == 'AXIS_ANGLE':
                        # this is a little roundabout but there's no better way right now
                        aa = mat.to_quaternion().to_axis_angle()
                        obj.rotation_axis_angle = (aa[1], *aa[0])
                        obj.keyframe_insert(data_path="rotation_axis_angle", frame=f)
                    else:  # euler
                        # make sure euler rotation is compatible to previous frame
                        # NOTE: assume that on first frame, the starting rotation is appropriate
                        obj.rotation_euler = mat.to_euler(rot_mode, obj.rotation_euler)
                        obj.keyframe_insert(data_path="rotation_euler", frame=f)
                    # bake to keyframe
                    obj.keyframe_insert(data_path="location", frame=f)

                print("Baking frame %d" % f)

            # remove baked objects from simulation
            for obj in objects:
                bpy.context.view_layer.objects.active = obj
                bpy.ops.rigidbody.object_remove()

            # clean up keyframes
            for obj in objects:
                action = obj.animation_data.action
                for fcu in action.fcurves:
                    keyframe_points = fcu.keyframe_points
                    i = 1
                    # remove unneeded keyframes
                    while i < len(keyframe_points) - 1:
                        val_prev = keyframe_points[i - 1].co[1]
                        val_next = keyframe_points[i + 1].co[1]
                        val = keyframe_points[i].co[1]

                        if abs(val - val_prev) + abs(val - val_next) < 0.0001:
                            keyframe_points.remove(keyframe_points[i])
                        else:
                            i += 1
                    # use linear interpolation for better visual results
                    for keyframe in keyframe_points:
                        keyframe.interpolation = 'LINEAR'

    def bake_camera(self, camera_rt, frames):
        self.camera_T = -camera_rt[:, :3, :3].transpose((0, 2, 1)) @ camera_rt[:, :3, 3:]

        xy_min = np.min(self.camera_T[:, :2], axis=0)
        xy_max = np.max(self.camera_T[:, :2], axis=0)
        xy_length = np.max(np.abs(xy_max - xy_min))
        scale = 1.5
        if xy_length < 8:
            scale = 8 / xy_length
        elif xy_length > 10:
            scale = 10 / xy_length
        # Inside a front room, keep trajectory compact so clamping does not dominate.
        if self.front_room_bounds is not None:
            scale *= 0.35
        self.camera_T[:, :2] *= scale
        trajectory_vec = (self.camera_T[-1] - self.camera_T[0]).reshape(-1)
        cam_vec = np.array(self.cam_loc)
        cam_sign = np.sign(cam_vec * trajectory_vec)
        cam_sign *= -1
        cam_sign[2] = 1
        self.cam_sign = cam_sign.reshape(-1)
        time_ratio = self.camera_T.shape[0] / (frames[-1] - frames[0])
        initial_r = np.linalg.norm(cam_vec[:2])

        # Seed camera inside the room if bounds exist.
        if self.front_room_bounds is not None:
            self.cam_loc, _ = self.clamp_to_front_room(self.cam_loc)
            self.cam_lookat, _ = self.clamp_to_front_room(self.cam_lookat)
            self.set_cam(self.cam_loc, self.cam_lookat)

        # set camera poses
        for cam_idx in range(0, self.camera_T.shape[0] - 1):
            frame_nr = frames[0] + int(cam_idx / time_ratio)
            bpy.context.scene.frame_set(frame_nr)
            bpy.context.scene.camera.keyframe_insert(data_path="location", frame=frame_nr)
            bpy.context.scene.camera.keyframe_insert(data_path="rotation_euler", frame=frame_nr)

            frame_next = frames[0] + int((cam_idx + 1) / time_ratio)
            bpy.context.scene.frame_set(frame_next)
            delta_T = self.camera_T[cam_idx + 1] - self.camera_T[cam_idx]
            delta_T = delta_T.reshape(-1)
            delta_T = delta_T * self.cam_sign
            delta_T *= self.scale_factor
            print('delta_T', delta_T)
            # Soft-track look-at toward asset centroid. Outdoor uses a distance
            # gate; inside a front room that gate is often empty (fit shrinks
            # scale_factor / moves content), so fall back to all assets / keep lookat.
            asset_locs = []
            for obj in self.assets_set:
                if obj is None:
                    continue
                t = np.array(obj.matrix_world.translation, dtype=np.float64)
                if self.front_room_bounds is not None:
                    asset_locs.append(t)
                elif np.max(np.abs(t)) < 3 * self.scale_factor:
                    asset_locs.append(t)
            if asset_locs:
                mean_location = np.mean(asset_locs, axis=0)
                if np.isfinite(mean_location).all():
                    self.cam_lookat = (
                        self.cam_lookat * 0.95
                        + mathutils.Vector(mean_location.tolist()) * 0.05
                    )

            self.cam_loc = self.cam_loc + mathutils.Vector([delta_T[0], delta_T[1], delta_T[2]])
            if self.front_room_bounds is None:
                if np.linalg.norm(np.array(self.cam_loc[:2])) < initial_r * 0.75:
                    self.cam_loc[:2] = self.cam_loc[:2] / np.linalg.norm(np.array(self.cam_loc[:2])) * initial_r * 0.75
                cam_height_max = 3 * self.scale_factor
                if self.cam_loc[2] > cam_height_max:
                    self.cam_loc[2] = cam_height_max
                    self.cam_sign[2] *= -1
                if self.cam_loc[2] < 0.5 * self.scale_factor:
                    self.cam_loc[2] = 0.5 * self.scale_factor
                    self.cam_sign[2] *= -1
            else:
                # Keep camera + look-at inside the static world-fixed room for the whole sequence.
                self.cam_loc, self.cam_sign = self.clamp_to_front_room(self.cam_loc, self.cam_sign)
                self.cam_lookat, _ = self.clamp_to_front_room(self.cam_lookat)
            self.set_cam(self.cam_loc, self.cam_lookat)
            print('inserting camera keyframe {}, delta_T:{}'.format(frame_next, delta_T))
            # add camera lcoation and rotation keyframe
            bpy.context.scene.camera.keyframe_insert(data_path="location", frame=frame_next)
            bpy.context.scene.camera.keyframe_insert(data_path="rotation_euler", frame=frame_next)

    def render(self):
        """Renders all frames (or a subset) of the animation.
        """
        print("Using scratch rendering folder: '%s'" % self.scratch_dir)
        self.apply_num_frames_limit()
        # setup rigid world cache
        bpy.context.scene.rigidbody_world.point_cache.frame_start = 1
        bpy.context.scene.rigidbody_world.point_cache.frame_end = bpy.context.scene.frame_end + 1
        bpy.context.view_layer.objects.active = self.assets_set[0]

        self.set_render_engine()
        self.clear_scene()

        absolute_path = os.path.abspath(self.scratch_dir)

        frames = range(bpy.context.scene.frame_start, bpy.context.scene.frame_end + 1)
        print('Rendering frames {}..{} ({} frames)'.format(
            frames[0], frames[-1], len(frames)))

        # add forces
        for frame_nr in frames:
            if frame_nr % self.force_interval == 1 and self.add_force:
                # add keyframe to force strength
                bpy.context.scene.frame_set(frame_nr)
                force_loc_list = np.random.uniform(np.array([-4, -4, -5]), np.array([4, 4, -3]),
                                                   size=(self.num_assets * 50, 3)) * self.scale_factor
                force_loc_list = self.farthest_point_sampling(force_loc_list, self.force_num)
                print('force_loc_list', force_loc_list)
                for i in range(len(self.gso_force)):
                    force_source = self.gso_force[i]
                    # select obj
                    force_source.field.strength = np.random.uniform(500, 1000) * self.scale_factor
                    force_source.field.distance_max = 1000
                    force_loc_list[i][2] *= 5
                    force_source.location = force_loc_list[i]
                    force_source.keyframe_insert(data_path='location', frame=frame_nr)
                    force_source.keyframe_insert(data_path='location', frame=frame_nr + self.force_interval - 1)
                    force_source.keyframe_insert(data_path='field.strength', frame=frame_nr)
                    force_source.keyframe_insert(data_path='field.strength', frame=frame_nr + self.force_step - 1)
                    force_source.keyframe_insert(data_path='field.distance_max', frame=frame_nr)
                    force_source.keyframe_insert(data_path='field.distance_max', frame=frame_nr + self.force_step - 1)
                    force_source.field.strength *= 0  # disable force
                    force_source.field.distance_max *= 0
                    force_source.keyframe_insert(data_path='field.strength', frame=frame_nr + self.force_step)
                    force_source.keyframe_insert(data_path='field.strength', frame=frame_nr + self.force_interval - 1)
                    force_source.keyframe_insert(data_path='field.distance_max', frame=frame_nr + self.force_step)
                    force_source.keyframe_insert(data_path='field.distance_max',
                                                 frame=frame_nr + self.force_interval - 1)

        # bpy.ops.wm.save_as_mainfile(filepath=os.path.join(absolute_path, 'scene1.blend'))
        # bake rigid body simulation

        bpy.ops.object.select_all(action='SELECT')
        bpy.context.view_layer.objects.active = self.assets_set[0]
        print('start baking')
        self.bake_to_keyframes(frames[0], frames[-1], 1)
        print('baking done')
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(absolute_path, 'scene.blend'))

        camdata = self.camera.data
        focal = camdata.lens  # mm
        sensor_width = camdata.sensor_width  # mm
        sensor_height = camdata.sensor_height  # mm
        scene_info = {'sensor_width': sensor_width, 'sensor_height': sensor_height, 'focal_length': focal,
                      'assets': ['background']}
        scene_info['assets'] += [x.data.name for x in self.assets_set]
        # List of character folder names (length == num people). Keep a string
        # alias for older single-character consumers.
        scene_info['character'] = list(self.character_names) if self.character_names else self.character_name
        if getattr(self, 'front_room_source', None):
            scene_info['front_room'] = self.front_room_source
        # Object names (cryptomatte / export_obj keys) for wall/ceiling/floor shell meshes.
        room_objs = [o for o in (getattr(self, 'front_room_objs', None) or [])
                     if o is not None and o.type == 'MESH']
        if room_objs:
            scene_info['front_room_assets'] = [o.name for o in room_objs]
        json.dump(scene_info, open(os.path.join(self.scratch_dir, 'scene_info.json'), 'w'))

        use_multiview = self.views > 1

        self.set_exr_output_path(os.path.join(self.scratch_dir, "exr", "frame_"))
        # --- starts rendering

        if not use_multiview:
            camera_save_dir = os.path.join(self.scratch_dir, 'cam')
            obj_save_dir = os.path.join(self.scratch_dir, 'obj')
            os.makedirs(camera_save_dir, exist_ok=True)
            os.makedirs(obj_save_dir, exist_ok=True)
            # set camera poses from real camera trajectory
            camera_files = glob.glob(os.path.join(self.camera_path, '*/*.txt'))
            # filter out small files
            camera_files = [c for c in camera_files if os.path.getsize(c) > 5000]
            camera_file = np.random.choice(camera_files)
            print('camera file: ', camera_file)
            camera_rt = np.loadtxt(camera_file, skiprows=1)[:, 7:].reshape(-1, 3, 4)
            self.bake_camera(camera_rt, frames)

            bpy.ops.wm.save_as_mainfile(filepath=os.path.join(absolute_path, 'scene.blend'))
            erp_exr_prefix = os.path.join(self.scratch_dir, "exr", "frame_")
            erp_depth_dir = os.path.join(self.scratch_dir, "depths_erp")
            if self.render_erp:
                os.makedirs(os.path.join(self.scratch_dir, "images_erp"), exist_ok=True)
                os.makedirs(erp_depth_dir, exist_ok=True)
            for frame_nr in frames:
                bpy.context.scene.frame_set(frame_nr)

                bpy.context.scene.camera = self.camera
                # Unit camera scale before render+RT export (front-room fit must not scale cams).
                for cam_obj in (self.camera, getattr(self, 'camera_erp', None)):
                    if cam_obj is not None and any(abs(float(s) - 1.0) > 1e-6 for s in cam_obj.scale):
                        cam_obj.scale = mathutils.Vector((1.0, 1.0, 1.0))
                bpy.context.view_layer.update()
                bpy.context.scene.render.resolution_x = RESULOUTION_X
                bpy.context.scene.render.resolution_y = RESULOUTION_Y
                self.set_exr_output_path(erp_exr_prefix)
                self.set_erp_depth_output_path(None)

                bpy.context.scene.render.filepath = os.path.join(
                    self.scratch_dir, "images", f"frame_{frame_nr:04d}.png")

                bpy.ops.render.render(animation=False, write_still=True)

                modelview_matrix = bpy.context.scene.camera.matrix_world.inverted()
                K = get_calibration_matrix_K_from_blender(bpy.context.scene, mode='simple')

                np.savetxt(os.path.join(camera_save_dir, f"RT_{frame_nr:04d}.txt"), modelview_matrix)
                np.savetxt(os.path.join(camera_save_dir, f"K_{frame_nr:04d}.txt"), K)
                print("Rendered frame '%s'" % bpy.context.scene.render.filepath)

                if self.render_erp and self.camera_erp is not None:
                    # ERP RGB + radial depth (Cycles Z = distance to optical center).
                    # Mute perspective multilayer EXR; write depth-only OpenEXR instead.
                    self.set_exr_output_path(None)
                    self.set_erp_depth_output_path(erp_depth_dir)
                    bpy.context.scene.camera = self.camera_erp
                    bpy.context.scene.render.resolution_x = ERP_RESOLUTION_X
                    bpy.context.scene.render.resolution_y = ERP_RESOLUTION_Y
                    bpy.context.scene.render.filepath = os.path.join(
                        self.scratch_dir, "images_erp", f"frame_{frame_nr:04d}.png")
                    bpy.ops.render.render(animation=False, write_still=True)
                    print("Rendered ERP frame '%s'" % bpy.context.scene.render.filepath)

                    # Restore perspective camera / resolution for the next frame.
                    bpy.context.scene.camera = self.camera
                    bpy.context.scene.render.resolution_x = RESULOUTION_X
                    bpy.context.scene.render.resolution_y = RESULOUTION_Y
                    self.set_erp_depth_output_path(None)
                    self.set_exr_output_path(erp_exr_prefix)
        else:
            # set camera poses from real camera trajectory
            camera_files = glob.glob(os.path.join(self.camera_path, '*/*.txt'))
            # filter out small files
            camera_files = [c for c in camera_files if os.path.getsize(c) > 5000]
            camera_files = np.random.choice(camera_files, self.views, replace=False)
            print('camera files: ', camera_files)

            self.camera_list = []
            for i in range(self.views):
                # create new cameras
                bpy.ops.object.camera_add(enter_editmode=False, align='VIEW', location=(0, 0, 0), rotation=(0, 0, 0))
                self.camera_list.append(bpy.context.object)

                self.camera = self.camera_list[i]
                bpy.context.scene.camera = self.camera

                # setup camera
                self.cam_loc = mathutils.Vector((np.random.uniform(-3, -3.5) * np.random.choice((-1, 1)),
                                                 np.random.uniform(-3, -3.5) * np.random.choice((-1, 1)),
                                                 np.random.uniform(1, 2.5))) * self.scale_factor
                self.cam_lookat = mathutils.Vector((0, 0, 0.5)) * self.scale_factor
                self.set_cam(self.cam_loc, self.cam_lookat)
                self.camera.data.lens = FOCAL_LENGTH
                self.camera.data.clip_end = 10000
                self.camera.data.sensor_width = SENSOR_WIDTH

                camera_file = camera_files[i]
                camera_rt = np.loadtxt(camera_file, skiprows=1)[:, 7:].reshape(-1, 3, 4)
                self.bake_camera(camera_rt, frames)

            bpy.ops.wm.save_as_mainfile(filepath=os.path.join(absolute_path, 'scene.blend'))
            for frame_nr in frames:
                bpy.context.scene.frame_set(frame_nr)

                for i in range(len(self.camera_list)):
                    camera_save_dir = os.path.join(self.scratch_dir, 'cam',"view{}".format(i))
                    if not os.path.exists(camera_save_dir):
                        os.makedirs(camera_save_dir)
                    bpy.context.scene.camera = self.camera_list[i]
                    self.set_exr_output_path(os.path.join(self.scratch_dir, "view{}".format(i), "exr", "frame_"))
                    bpy.context.scene.render.filepath = os.path.join(
                        self.scratch_dir, "view{}".format(i), "images", f"frame_{frame_nr:04d}.png")

                    bpy.ops.render.render(animation=False, write_still=True)

                    modelview_matrix = bpy.context.scene.camera.matrix_world.inverted()
                    K = get_calibration_matrix_K_from_blender(bpy.context.scene, mode='simple')

                    np.savetxt(os.path.join(camera_save_dir, f"RT_{frame_nr:04d}.txt"), modelview_matrix)
                    np.savetxt(os.path.join(camera_save_dir, f"K_{frame_nr:04d}.txt"), K)
                    print("Rendered frame '%s'" % bpy.context.scene.render.filepath)



def get_calibration_matrix_K_from_blender(scene, mode='simple'):
    scale = scene.render.resolution_percentage / 100
    width = scene.render.resolution_x * scale  # px
    height = scene.render.resolution_y * scale  # px

    camdata = scene.camera.data
    K = np.zeros((3, 3), dtype=np.float32)

    if mode == 'simple':
        aspect_ratio = width / height
        K = np.zeros((3, 3), dtype=np.float32)
        K[0][0] = width / 2 / np.tan(camdata.angle / 2)
        K[1][1] = height / 2. / np.tan(camdata.angle / 2) * aspect_ratio
        K[0][2] = width / 2.
        K[1][2] = height / 2.
        K[2][2] = 1.
        K.transpose()

    if mode == 'complete':

        focal = camdata.lens  # mm
        sensor_width = camdata.sensor_width  # mm
        sensor_height = camdata.sensor_height  # mm
        pixel_aspect_ratio = scene.render.pixel_aspect_x / scene.render.pixel_aspect_y

        if (camdata.sensor_fit == 'VERTICAL'):
            # the sensor height is fixed (sensor fit is horizontal),
            # the sensor width is effectively changed with the pixel aspect ratio
            s_u = width / sensor_width / pixel_aspect_ratio
            s_v = height / sensor_height
        else:  # 'HORIZONTAL' and 'AUTO'
            # the sensor width is fixed (sensor fit is horizontal),
            # the sensor height is effectively changed with the pixel aspect ratio
            pixel_aspect_ratio = scene.render.pixel_aspect_x / scene.render.pixel_aspect_y
            s_u = width / sensor_width
            s_v = height * pixel_aspect_ratio / sensor_height

        # parameters of intrinsic calibration matrix K
        alpha_u = focal * s_u
        alpha_v = focal * s_v
        u_0 = width / 2
        v_0 = height / 2
        skew = 0  # only use rectangular pixels

        K = np.array([
            [alpha_u, skew, u_0],
            [0, alpha_v, v_0],
            [0, 0, 1]
        ], dtype=np.float32)

    return K


if __name__ == "__main__":
    import sys

    argv = sys.argv

    if "--" not in argv:
        argv = []
    else:
        argv = argv[argv.index("--") + 1:]

    print("argsv:{0}".format(argv))
    parser = argparse.ArgumentParser(description='Render Motion in 3D Environment for HuMoR Generation.')
    parser.add_argument('--character_root', type=str, metavar='PATH', default='./data/robots/')
    parser.add_argument('--use_character', type=str, metavar='PATH', default=None)
    parser.add_argument('--camera_root', type=str, metavar='PATH', default='./data/camera_trajectory/MannequinChallenge')
    parser.add_argument('--motion_root', type=str, metavar='PATH', default='./data/motions/')
    parser.add_argument('--partnet_root', type=str, metavar='PATH', default='./data/partnet/')
    parser.add_argument('--gso_root', type=str, metavar='PATH', default='./data/GSO/')
    parser.add_argument('--background_hdr_path', type=str, default='./data/hdri/')
    parser.add_argument('--scene_root', type=str, default='./data/blender_assets/hdri.blend')
    parser.add_argument('--output_dir', type=str, metavar='PATH', default='./',
                        help='img save dir')
    parser.add_argument('--output_name', type=str, metavar='PATH',
                        help='img save name',
                        default='test')
    # parser.add_argument('--start_frame', type=int, default=0)
    parser.add_argument('--force_step', type=int, default=3)
    parser.add_argument('--force_interval', type=int, default=120)
    parser.add_argument('--force_num', type=int, default=3)
    parser.add_argument('--add_force', action='store_true', default=False)
    parser.add_argument('--num_assets', type=int, default=8)
    parser.add_argument('--num_characters', type=int, default=3,
                        help='Number of human characters to spawn (each with its own motion)')
    parser.add_argument('--use_gpu', action='store_true', default=False)
    parser.add_argument('--indoor', action='store_true', default=False)
    parser.add_argument('--views', type=int, default=1)
    parser.add_argument('--render_engine', type=str, default='CYCLES', choices=['BLENDER_EEVEE', 'CYCLES'])
    parser.add_argument('--render_erp', action='store_true', default=False,
                        help='Also render equirectangular (ERP) panoramic RGB alongside perspective frames')
    parser.add_argument('--num_frames', type=int, default=300,
                        help='Only generate the first N frames (1..N). Use 0 for the full sequence.')
    parser.add_argument('--floor_texture_root', type=str, default='./data/floor_texture',
                        help='Directory of PBR floor materials (*/textures/*_diff_*). Empty to disable.')
    parser.add_argument('--wall_texture_root', type=str, default='./data/wall_texture',
                        help='Directory of wall materials (*/**/*.blend with packed maps). Empty to disable.')
    parser.add_argument('--ceiling_texture_root', type=str, default='./data/ceiling_texture',
                        help='Directory of ceiling materials (*/**/*.blend). Empty to disable.')
    parser.add_argument('--no_front_room', action='store_true', default=False,
                        help='Disable adding a random 3D-FRONT room shell (enabled by default for outdoor)')
    parser.add_argument('--front_scene_root', type=str,
                        default='./data/3d-front/3D-FRONT-TEST-SCENE',
                        help='Root of 3D-FRONT-TEST-SCENE (rooms with *_full.glb)')
    args = parser.parse_args(argv)
    print("args:{0}".format(args))

    ## Load the world
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    floor_tex = args.floor_texture_root if args.floor_texture_root else None
    wall_tex = args.wall_texture_root if args.wall_texture_root else None
    ceiling_tex = args.ceiling_texture_root if args.ceiling_texture_root else None
    use_front = not args.no_front_room
    renderer = Blender_render(scratch_dir=output_dir, render_engine=args.render_engine, use_gpu=args.use_gpu, character_path=args.character_root, motion_path=args.motion_root,
                              camera_path=args.camera_root, background_hdr_path=args.background_hdr_path, GSO_path=args.gso_root, num_assets=args.num_assets,
                              num_characters=args.num_characters,
                              custom_scene=args.scene_root, use_indoor_cam=args.indoor, partnet_path=args.partnet_root, use_character=args.use_character,
                              add_force=args.add_force, force_step=args.force_step, force_interval=args.force_interval, force_num=args.force_num,
                              views=args.views, render_erp=args.render_erp, num_frames=args.num_frames,
                              floor_texture_path=floor_tex, wall_texture_path=wall_tex, ceiling_texture_path=ceiling_tex,
                              use_front_room=use_front,
                              front_scene_root=args.front_scene_root)

    renderer.render()


