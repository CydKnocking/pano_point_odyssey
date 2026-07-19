"""Create ``data/blender_assets/hdri_plane_textured.blend`` from ``hdri_plane.blend``.

Differences vs the original template:
  - Plane is no longer a Cycles shadow catcher
  - Plane gets a simple placeholder Principled material (replaced at render time
    by a random PBR floor from ``data/floor_texture`` via
    ``render_human.apply_random_floor_texture``)
  - HDRI World setup is unchanged (sky + lighting only)

Run once with Blender:
  blender --background --python scripts/create_hdri_plane_textured.py
"""
from __future__ import annotations

import os
import sys

import bpy

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC = os.path.join(ROOT, 'data', 'blender_assets', 'hdri_plane.blend')
DST = os.path.join(ROOT, 'data', 'blender_assets', 'hdri_plane_textured.blend')


def build_placeholder_ground_material() -> bpy.types.Material:
  name = 'GroundPlaceholder'
  if name in bpy.data.materials:
    bpy.data.materials.remove(bpy.data.materials[name])
  mat = bpy.data.materials.new(name)
  mat.use_nodes = True
  nodes = mat.node_tree.nodes
  links = mat.node_tree.links
  nodes.clear()

  out = nodes.new('ShaderNodeOutputMaterial')
  out.location = (300, 0)
  bsdf = nodes.new('ShaderNodeBsdfPrincipled')
  bsdf.location = (0, 0)
  bsdf.inputs['Base Color'].default_value = (0.35, 0.28, 0.20, 1.0)
  bsdf.inputs['Roughness'].default_value = 0.9
  bsdf.inputs['Specular'].default_value = 0.05
  links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
  return mat


def configure_plane(plane: bpy.types.Object, mat: bpy.types.Material) -> None:
  plane.is_shadow_catcher = False
  plane.visible_camera = True
  plane.visible_diffuse = True
  plane.visible_glossy = True
  plane.visible_transmission = True
  plane.visible_volume_scatter = True
  plane.visible_shadow = True

  mesh = plane.data
  mesh.materials.clear()
  mesh.materials.append(mat)

  if plane.rigid_body is not None:
    plane.rigid_body.type = 'PASSIVE'


def main():
  if not os.path.isfile(SRC):
    print('ERROR: source template missing:', SRC)
    sys.exit(1)

  bpy.ops.wm.open_mainfile(filepath=SRC)
  plane = bpy.data.objects.get('Plane')
  if plane is None:
    print('ERROR: object Plane not found in', SRC)
    sys.exit(1)

  mat = build_placeholder_ground_material()
  configure_plane(plane, mat)

  os.makedirs(os.path.dirname(DST), exist_ok=True)
  bpy.ops.wm.save_as_mainfile(filepath=DST)

  print('Wrote', DST)
  print('  Plane.is_shadow_catcher =', plane.is_shadow_catcher)
  print('  Plane materials =', [m.name for m in plane.data.materials])
  print('  (PBR floor is assigned at render time from data/floor_texture)')


if __name__ == '__main__':
  main()
