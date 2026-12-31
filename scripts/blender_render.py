"""Draws a recorded run with Blender. It runs inside Blender, so it only uses what Blender brings along.

blender -b -P scripts/blender_render.py -- outputs/takes/charger_lamp.npz outputs/charger_lamp_real.mp4
    --speed 3          play it this many times faster than real time
    --samples 64       light rays for each pixel: more is cleaner and slower
    --size 1920 1080
    --studio           like a photo, with soft light, gloss and blur. Without it: the plain look of a simulator (a second each)
    --plain            the simple shapes of the simulation, without the detailed models
    --only 120 600      just these frames of the recording, as .png, to look at
    --part 0 2         every second picture, from the first: two of these can share the work

Every position comes from the recording. Only the materials, the light and the camera are added here.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_models import dress

TABLE_HEIGHT = 0.8


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("take", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--speed", type=int, default=3)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--size", type=int, nargs=2, default=(1920, 1080))
    parser.add_argument("--studio", action="store_true")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--only", type=int, nargs="+")
    parser.add_argument("--part", type=int, nargs=2, default=(0, 1))
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    take = dict(np.load(args.take))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    show = Show(take, args.plain)
    if args.studio:
        set_up(args)
    else:
        set_up_simple(args)
        show.watts = 3.0  # this look has no camera that adjusts to a bright lamp
    if args.only is not None:
        for k in args.only:
            start = time.time()
            show.at(k)
            bpy.context.scene.render.filepath = str(args.out.with_name(f"{args.out.stem}_{k}.png").resolve())
            bpy.ops.render.render(write_still=True)
            print(f"frame {k} took {time.time() - start:.1f} s")
        return
    frames = args.out.with_suffix("")
    frames.mkdir(parents=True, exist_ok=True)
    for k in range(args.part[0], len(take["bodies"]) // args.speed, args.part[1]):
        picture = frames / f"{k:05d}.png"
        if picture.exists():  # so that it can be stopped and carried on
            continue
        half = frames / f"half_{k:05d}.png"  # a picture only gets its name once it is complete
        show.at(k * args.speed)
        bpy.context.scene.render.filepath = str(half.resolve())
        bpy.ops.render.render(write_still=True)
        half.replace(picture)
    print("all pictures are there")


# --- the things ---------------------------------------------------------------------------------


class Show:
    def __init__(self, take: dict, plain: bool = False):
        self.take, self.bodies, self.watts = take, {}, 14.0
        for k in sorted(set(take["body"].tolist())):
            self.bodies[k] = bpy.data.objects.new(f"body_{k}", None)
            bpy.context.scene.collection.objects.link(self.bodies[k])
            self.bodies[k].rotation_mode = "QUATERNION"
        self.shapes = [self._shape(i) for i in range(len(take["shape"]))]
        self.lamp = self._lamp()
        if not plain:
            dress(self)

    def _shape(self, i: int):
        take = self.take
        kind, size = str(take["shape"][i]), take["size"][i][:3]
        if kind == "plane":
            mesh = grid(8, 8)
        elif kind == "mesh":
            mesh = bpy.data.meshes.get(f"mesh_{take['mesh'][i]}")
            if mesh is None:
                mesh = bpy.data.meshes.new(f"mesh_{take['mesh'][i]}")
                vertices, faces = take[f"vertices_{take['mesh'][i]}"], take[f"faces_{take['mesh'][i]}"]
                mesh.from_pydata(vertices.tolist(), [], faces.tolist())
                smooth(mesh)
            mesh = mesh.copy()  # each has a material of its own
        else:
            mesh = basic(kind, size)
        thing = bpy.data.objects.new(str(take["name"][i]) or f"shape_{i}", mesh)
        bpy.context.scene.collection.objects.link(thing)
        thing.parent = self.bodies[int(take["body"][i])]
        thing.rotation_mode = "QUATERNION"
        thing.location, thing.rotation_quaternion = take["position"][i], take["turn"][i]
        if kind == "box":  # nothing real has perfectly sharp edges
            edge = thing.modifiers.new("edge", "BEVEL")
            edge.width, edge.segments = float(min(0.0015, 0.35 * size.min())), 2
        mesh.materials.clear()
        mesh.materials.append(material_for(take, i))
        return thing

    def _lamp(self):
        light = bpy.data.lights.new("lamp", "POINT")
        light.color, light.shadow_soft_size = (1.0, 0.74, 0.42), 0.03
        thing = bpy.data.objects.new("lamp_light", light)
        bpy.context.scene.collection.objects.link(thing)
        bulbs = [i for i, name in enumerate(self.take["material"]) if name == "bulb"]
        if bulbs:
            thing.parent = self.shapes[bulbs[0]]
            thing.location = (0, 0, -0.04)
        return thing

    def at(self, k: int) -> None:
        """Everything where it was in this frame of the recording."""
        k = min(k, len(self.take["bodies"]) - 1)
        for body, holder in self.bodies.items():
            place = self.take["bodies"][k, body]
            holder.location, holder.rotation_quaternion = place[:3], place[3:]
        for j, i in enumerate(self.take["changing"]):
            size, first = self.take["changes"][k, j], self.take["size"][i][:3]
            self.shapes[i].scale = [float(a / b) if b else 1.0 for a, b in zip(size[:3], first, strict=True)]
            self.shapes[i].location = size[3:]
        on = bool(self.take["lamp"][k])
        self.lamp.data.energy = self.watts if on else 0.0
        glow("bulb", 6.0 if on else 0.0, (1.0, 0.80, 0.50))
        colour_of("power", (0.02, 0.60, 0.05) if self.take["power"][k] else (0.010, 0.020, 0.014))
        glow("power", 1.5 if self.take["power"][k] else 0.0, (0.15, 1.0, 0.35))


def basic(kind: str, size) -> bpy.types.Mesh:
    import bmesh

    shape = bmesh.new()
    a, b, c = (float(v) for v in size)
    if kind == "box":
        bmesh.ops.create_cube(shape, size=2.0)
        bmesh.ops.scale(shape, vec=(a, b, c), verts=shape.verts)
    elif kind in ("cylinder", "capsule"):
        bmesh.ops.create_cone(shape, cap_ends=True, segments=64, radius1=a, radius2=a, depth=2 * b)
    else:
        bmesh.ops.create_uvsphere(shape, u_segments=48, v_segments=24, radius=1.0)
        bmesh.ops.scale(shape, vec=(a, a, a) if kind == "sphere" else (a, b, c), verts=shape.verts)
    mesh = bpy.data.meshes.new(kind)
    shape.to_mesh(mesh)
    shape.free()
    if kind != "box":
        smooth(mesh)
    return mesh


def grid(x: float, y: float) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new("plane")
    mesh.from_pydata([(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)], [], [(0, 1, 2, 3)])
    return mesh


def smooth(mesh: bpy.types.Mesh, sharp: float = 35.0) -> None:
    """Round where it should be round, and an edge where there is one."""
    import bmesh

    shape = bmesh.new()
    shape.from_mesh(mesh)
    bmesh.ops.remove_doubles(shape, verts=shape.verts, dist=1e-6)
    for face in shape.faces:
        face.smooth = True
    for edge in shape.edges:
        edge.smooth = len(edge.link_faces) == 2 and edge.calc_face_angle(0.0) < math.radians(sharp)
    shape.to_mesh(mesh)
    shape.free()


# --- what they are made of ----------------------------------------------------------------------

# (roughness, metal, clear coat), by the name of the thing
FINISH = {
    "mug": (0.12, 0, 0.6), "bowl": (0.12, 0, 0.6), "plate": (0.12, 0, 0.6), "utensil_cup": (0.25, 0, 0.4),
    "can": (0.28, 0.85, 0), "fork": (0.18, 1, 0), "spoon": (0.18, 1, 0), "knife": (0.18, 1, 0),
    "apple": (0.22, 0, 0.5), "water_bottle": (0.35, 0.5, 0), "phone": (0.08, 0, 0.8), "ipad": (0.10, 0, 0.8),
    "earbuds": (0.15, 0, 0.6), "candle": (0.30, 0, 0.3), "wallet": (0.55, 0, 0), "paper_ball": (0.9, 0, 0),
    "wrapper": (0.25, 0.4, 0), "chip_bag": (0.25, 0.35, 0), "sticky_notes": (0.9, 0, 0), "textbook": (0.4, 0, 0.2),
    "novel": (0.5, 0, 0.1), "cookbook": (0.35, 0, 0.3), "notebook": (0.6, 0, 0), "laptop": (0.35, 0.3, 0),
    "trash_bin": (0.5, 0, 0), "dish_tub": (0.4, 0, 0), "lamp": (0.3, 0.1, 0.3), "wall": (0.95, 0, 0),
}  # fmt: skip


def material_for(take: dict, i: int) -> bpy.types.Material:
    kind, body = str(take["material"][i]), str(take["of"][i])
    colour = tuple(float(v) for v in take["colour"][i])
    look = kind.split("/")[-1] or f"{body}_{'_'.join(f'{v:.2f}' for v in colour)}"
    known = bpy.data.materials.get(look)
    if known:
        return known
    material = bpy.data.materials.new(look)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    skin = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    rough, metal, coat = FINISH.get(body, (0.45, 0, 0))
    if "/" in kind:  # the arms: painted aluminium and black plastic
        rough, metal, coat = (0.28, 0, 0.35) if "white" in look else (0.38, 0, 0.1)
    skin.inputs["Base Color"].default_value = (*(to_linear(v) for v in colour[:3]), 1)
    skin.inputs["Roughness"].default_value = rough
    skin.inputs["Metallic"].default_value = metal
    skin.inputs["Coat Weight"].default_value = coat
    if colour[3] < 0.9 and kind != "power":  # the lenses of the glasses
        skin.inputs["Transmission Weight"].default_value = 1.0
        skin.inputs["Roughness"].default_value = 0.0
    if kind in ("wood", "walnut"):
        dark, light = (
            ((0.30, 0.17, 0.08), (0.52, 0.33, 0.17))
            if kind == "wood"
            else ((0.05, 0.025, 0.012), (0.14, 0.075, 0.04))
        )
        wood(nodes, links, skin, dark, light)
    if kind == "floor":
        wood(nodes, links, skin, (0.10, 0.075, 0.055), (0.20, 0.155, 0.115), planks=True)
    return material


def to_linear(v: float) -> float:
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def wood(nodes, links, skin, dark, light, planks: bool = False) -> None:
    """Grain: noise that is stretched a lot along one direction."""
    where, stretch = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeMapping")
    links.new(where.outputs["Object"], stretch.inputs["Vector"])
    stretch.inputs["Scale"].default_value = (22.0, 1.3, 22.0)
    grain = nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value, grain.inputs["Detail"].default_value = 3.0, 12.0
    grain.inputs["Roughness"].default_value, grain.inputs["Distortion"].default_value = 0.65, 0.6
    links.new(stretch.outputs["Vector"], grain.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.30, 0.72
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (*dark, 1), (*light, 1)
    links.new(grain.outputs[0], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], skin.inputs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 0.12, 0.001
    links.new(grain.outputs[0], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], skin.inputs["Normal"])
    skin.inputs["Roughness"].default_value = 0.42
    if planks:
        boards = nodes.new("ShaderNodeTexBrick")
        boards.inputs["Scale"].default_value = 1.0
        boards.inputs["Brick Width"].default_value, boards.inputs["Row Height"].default_value = 1.6, 0.14
        boards.inputs["Mortar Size"].default_value = 0.002
        boards.inputs["Color1"].default_value, boards.inputs["Color2"].default_value = (
            (1, 1, 1, 1),
            (0.72, 0.72, 0.72, 1),
        )
        boards.inputs["Mortar"].default_value = (0.15, 0.15, 0.15, 1)
        links.new(where.outputs["Object"], boards.inputs["Vector"])
        both = nodes.new("ShaderNodeVectorMath")
        both.operation = "MULTIPLY"
        links.new(ramp.outputs["Color"], both.inputs[0])
        links.new(boards.outputs["Color"], both.inputs[1])
        links.new(both.outputs["Vector"], skin.inputs["Base Color"])


def colour_of(name: str, colour) -> None:
    """A recording holds the colours of its end, and this light only goes on along the way."""
    material = bpy.data.materials.get(name)
    if material:
        skin = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
        skin.inputs["Base Color"].default_value = (*colour, 1)


def glow(name: str, strength: float, colour) -> None:
    material = bpy.data.materials.get(name)
    if material:
        skin = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
        skin.inputs["Emission Color"].default_value = (*colour, 1)
        skin.inputs["Emission Strength"].default_value = strength


# --- light and camera ---------------------------------------------------------------------------


def set_up(args) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    use_graphics_card(scene)
    scene.cycles.samples, scene.cycles.use_denoising = args.samples, True
    scene.cycles.use_adaptive_sampling, scene.cycles.adaptive_threshold = True, 0.03
    scene.cycles.denoising_quality = scene.cycles.denoising_prefilter = "FAST"  # half the time of a picture
    scene.cycles.max_bounces, scene.cycles.diffuse_bounces, scene.cycles.glossy_bounces = 5, 3, 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.caustics_reflective = scene.cycles.caustics_refractive = False
    scene.render.resolution_x, scene.render.resolution_y = args.size
    scene.render.use_persistent_data = True  # nothing is rebuilt between two frames unless it moved
    scene.view_settings.view_transform, scene.view_settings.look = "AgX", "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("room")
    scene.world.use_nodes = True
    sky = next(node for node in scene.world.node_tree.nodes if node.type == "BACKGROUND")
    sky.inputs["Color"].default_value, sky.inputs["Strength"].default_value = (0.75, 0.83, 1.0, 1), 0.22
    # A big window on the left, a soft light from the ceiling.
    area("window", (0.9, -2.3, 1.9), (0, 0.1, TABLE_HEIGHT), (1.1, 1.3), 95, (1.0, 0.93, 0.84))
    area("ceiling", (0.9, 0.9, 2.9), (0, 0, TABLE_HEIGHT), (1.6, 1.6), 16, (1.0, 0.97, 0.93))
    camera = bpy.data.cameras.new("camera")
    camera.lens, camera.dof.use_dof = 40, True
    camera.dof.focus_distance, camera.dof.aperture_fstop = 2.15, 4.0
    eye = bpy.data.objects.new("camera", camera)
    scene.collection.objects.link(eye)
    eye.matrix_world = looking(Vector((2.15, -0.22, 1.80)), Vector((0.0, 0.0, 1.0)))
    scene.camera = eye


def set_up_simple(args) -> None:
    """The look of a simulator: even light, matt surfaces, pale wood and the camera of `scene.py`. Only the things look real."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = min(args.samples, 32)
    scene.render.resolution_x, scene.render.resolution_y = args.size
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("room")
    scene.world.use_nodes = True
    sky = next(node for node in scene.world.node_tree.nodes if node.type == "BACKGROUND")
    sky.inputs["Color"].default_value, sky.inputs["Strength"].default_value = (0.95, 0.97, 1.0, 1), 0.50
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy, sun.angle, sun.color = 1.35, math.radians(6), (1.0, 0.98, 0.95)
    thing = bpy.data.objects.new("sun", sun)
    scene.collection.objects.link(thing)
    thing.matrix_world = looking(Vector((0.9, -1.0, 2.6)), Vector((0.0, 0.0, TABLE_HEIGHT)))
    camera = bpy.data.cameras.new("camera")
    camera.sensor_fit, camera.angle = "VERTICAL", math.radians(42)
    eye = bpy.data.objects.new("camera", camera)
    scene.collection.objects.link(eye)
    eye.matrix_world = looking(
        Vector((1.55, 0.0, 1.15 + TABLE_HEIGHT)), Vector((-0.05, 0.0, 0.10 + TABLE_HEIGHT))
    )
    scene.camera = eye
    for material in bpy.data.materials:
        skin = (
            next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if material.node_tree
            else None
        )
        if skin is None or skin.inputs["Transmission Weight"].default_value:
            continue
        links = material.node_tree.links
        if material.name == "wood":  # pale, with a grain that can hardly be seen
            ramp = next(node for node in material.node_tree.nodes if node.type == "VALTORGB").color_ramp
            for stop, colour in zip(ramp.elements, ((0.80, 0.68, 0.54), (0.87, 0.76, 0.63)), strict=True):
                stop.color = (*(to_linear(v) for v in colour), 1)
            for link in list(skin.inputs["Normal"].links):
                links.remove(link)
        if material.name in PLAIN:
            for link in [*skin.inputs["Base Color"].links, *skin.inputs["Normal"].links]:
                links.remove(link)
            skin.inputs["Base Color"].default_value = (*(to_linear(v) for v in PLAIN[material.name]), 1)
        for slot in ("Roughness", "Metallic"):
            for link in list(skin.inputs[slot].links):
                links.remove(link)
        skin.inputs["Coat Weight"].default_value = 0
        skin.inputs["Roughness"].default_value = max(skin.inputs["Roughness"].default_value, 0.55)
        skin.inputs["Metallic"].default_value *= 0.25
        skin.inputs["Specular IOR Level"].default_value = 0.25


PLAIN = {
    "floor": (0.55, 0.53, 0.51),
    "paint": (0.62, 0.66, 0.70),
    "walnut": (0.36, 0.25, 0.18),
}


def looking(place: Vector, at: Vector) -> Matrix:
    turn: Quaternion = (at - place).to_track_quat("-Z", "Y")
    return Matrix.Translation(place) @ turn.to_matrix().to_4x4()


def area(name: str, place, at, size, watts: float, colour) -> None:
    light = bpy.data.lights.new(name, "AREA")
    light.shape, light.size, light.size_y, light.energy, light.color = "RECTANGLE", *size, watts, colour
    thing = bpy.data.objects.new(name, light)
    bpy.context.scene.collection.objects.link(thing)
    thing.matrix_world = looking(Vector(place), Vector(at))


def use_graphics_card(scene) -> None:
    settings = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("HIP", "OPTIX", "CUDA", "METAL"):
        try:
            settings.compute_device_type = kind
        except TypeError:
            continue
        settings.get_devices()
        cards = [device for device in settings.devices if device.type == kind]
        if cards:
            for device in settings.devices:
                device.use = device.type == kind
            scene.cycles.device = "GPU"
            print("drawing on", cards[0].name)
            return
    print("drawing on the processor: slow")


if __name__ == "__main__":
    main()
