"""Dresses the plain shapes of a recorded run in detailed models. Runs inside Blender, for blender_render.py.

Every model is stretched to fill exactly the space of the thing that the arms really held, so nothing is moved or hidden:
only its looks change. The scans come from scripts/get_models.py. What no free model was found for is built here, with
the labels of scripts/draw_labels.py.
"""

import math
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

MODELS = Path(__file__).resolve().parents[1] / "models"
AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
UP_FACING_CHAIR = ("+y", "-x", "+z")  # a model that faces us, turned so that it faces the chair


def dress(show) -> None:
    """Replaces what a model exists for, and leaves the rest as it is."""
    take = show.take
    for name in sorted(set(take["of"].tolist())):
        mine = [i for i, of in enumerate(take["of"]) if of == name]
        holder = show.bodies[int(take["body"][mine[0]])]
        box = around([show.shapes[i] for i in mine])
        if name in SCANS:
            keep = scan(holder, box, **SCANS[name])
        elif name in MADE:
            keep = MADE[name](Maker(holder, name), box)
        else:
            continue
        for i in mine:
            show.shapes[i].hide_render = not (keep and keep(str(take["shape"][i]), take["size"][i]))
            if name == "mug":  # the scanned mug is narrower further down, and the coffee would stick out
                show.shapes[i].scale = (0.78, 0.78, 1)


def around(things) -> tuple[Vector, Vector]:
    """The box around some shapes, measured in the frame of the body they belong to."""
    points = [thing.matrix_basis @ Vector(corner) for thing in things for corner in thing.bound_box]
    return Vector(map(min, zip(*points, strict=True))), Vector(map(max, zip(*points, strict=True)))


# --- scans --------------------------------------------------------------------------------------


def scan(
    holder,
    box,
    model,
    axes=("+x", "+y", "+z"),
    part="",
    tip=False,
    change=None,
    extra=None,
    keep=None,
    **look,
):
    """Puts a model in this box. `axes` says where its own x, y and z go."""
    pieces = [thing for thing in loaded(model) if part in thing.name]
    fit = bpy.data.objects.new("fit", None)
    bpy.context.scene.collection.objects.link(fit)
    for piece in pieces:
        mesh = piece.data.copy()
        mesh.transform(piece.matrix_world)
        if change:
            change(mesh)
        thing = bpy.data.objects.new(f"{model}_{piece.name}", mesh)
        bpy.context.scene.collection.objects.link(thing)
        thing.parent = fit
        if look:
            for k, material in enumerate(mesh.materials):
                mesh.materials[k] = changed(material, **look)
    points = np.concatenate([corners(child.data) for child in fit.children])
    if tip and thin_end(points) < 0:
        axes = tuple({"+": "-", "-": "+"}[a[0]] + a[1] if a[1] in "zx" else a for a in axes)
    if extra:
        extra(fit, points)
    turn = Matrix([[float(sign + "1") * v for v in AXES[axis]] for sign, axis in axes]).transposed()
    turned = points @ np.array(turn).T
    low, high = Vector(turned.min(0)), Vector(turned.max(0))
    scale = Matrix.Diagonal([(b - a) / max(h - w, 1e-6) for a, b, w, h in zip(*box, low, high, strict=True)])
    middle, own = (box[0] + box[1]) / 2, (low + high) / 2
    fit.parent = holder
    fit.matrix_basis = (
        Matrix.Translation(middle) @ (scale @ turn).to_4x4() @ Matrix.Translation(-(turn.inverted() @ own))
    )
    return keep


def corners(mesh) -> np.ndarray:
    points = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", points)
    return points.reshape(-1, 3)


def thin_end(points: np.ndarray) -> int:
    """At which end of its x axis is it sharp: 1 or -1?"""
    x, reach = points[:, 0], np.ptp(points[:, 0]) * 0.02
    wide = [np.ptp(points[near][:, 1:], axis=0).max() for near in (x > x.max() - reach, x < x.min() + reach)]
    return 1 if wide[0] < wide[1] else -1


_loaded: dict[str, list] = {}


def loaded(name: str) -> list:
    if name in _loaded:
        return _loaded[name]
    folder, before = MODELS / name, set(bpy.data.objects)
    if (folder / "meshes" / "model.obj").exists():
        bpy.ops.wm.obj_import(filepath=str(folder / "meshes" / "model.obj"), forward_axis="Y", up_axis="Z")
        picture = bpy.data.images.load(str(folder / "materials" / "textures" / "texture.png"))
        skin = material(f"scan_{name}", rough=0.42, picture=picture)
        for thing in set(bpy.data.objects) - before:
            thing.data.materials.clear()
            thing.data.materials.append(skin)
            thing.data.shade_smooth()
    else:
        file = next(iter([*folder.glob("*.gltf"), *folder.glob("*.glb")]))
        bpy.ops.import_scene.gltf(filepath=str(file))
    bpy.context.view_layer.update()
    new = [thing for thing in bpy.data.objects if thing not in before]
    for thing in new:
        thing.hide_render = True
    _loaded[name] = [thing for thing in new if thing.type == "MESH"]
    return _loaded[name]


def changed(material, **look):
    """The same material, but rougher, glossier or of metal."""
    name = f"{material.name}_{'_'.join(map(str, look.values()))}"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    material = material.copy()
    material.name = name
    skin = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    for what, value in look.items():
        slot = skin.inputs[
            {"rough": "Roughness", "metal": "Metallic", "coat": "Coat Weight", "colour": "Base Color"}[what]
        ]
        for link in list(slot.links):
            material.node_tree.links.remove(link)
        slot.default_value = (*value, 1) if what == "colour" else value
    return material


def without(rule):
    """Cuts off the part of a scan where the rule holds, given its points in centimetres."""

    def cut(mesh) -> None:
        gone = rule(*(corners(mesh) * 100).T)
        shape = bmesh.new()
        shape.from_mesh(mesh)
        shape.verts.ensure_lookup_table()
        bmesh.ops.delete(shape, geom=[shape.verts[k] for k in np.flatnonzero(gone)], context="VERTS")
        shape.to_mesh(mesh)
        shape.free()

    return cut


def folded(mesh) -> None:
    """Folds the arms of the glasses behind the lenses."""
    points = corners(mesh).copy()
    x, y, hinge, start = points[:, 0].copy(), points[:, 1].copy(), 0.066, 0.012
    side = np.sign(x)
    arm = (np.abs(x) > 0.058) & (y > start)
    points[arm, 0] = (side * hinge - side * (y - start) * 0.97)[arm]
    points[arm, 1] = (start + 0.002 + 0.005 * (side > 0) + 0.25 * (np.abs(x) - hinge).clip(0))[arm]
    mesh.vertices.foreach_set("co", points.ravel())
    mesh.update()


def laptop_screen(fit, points) -> None:
    """The scanned laptop has a blue film over its screen. This puts a picture in front of it."""
    y, z = points[:, 1], points[:, 2]
    glass = [(y[(abs(z - h) < 0.012) & (abs(points[:, 0]) < 0.14)].min(), h) for h in (0.055, 0.170)]
    (y0, z0), (y1, z1) = glass
    slope = (y1 - y0) / (z1 - z0)

    def at(x, h, front):
        return (x, y0 + (h - z0) * slope - front, h)

    for name, wide, low, high, front in (
        ("frame", 0.1495, 0.0275, 0.1845, 0.0008),
        ("laptop_screen", 0.137, 0.044, 0.1765, 0.0014),
    ):
        skin = material("black", (0.01, 0.01, 0.012), 0.2) if name == "frame" else glowing(name, 1.3)
        quad(
            fit,
            [at(-wide, low, front), at(wide, low, front), at(wide, high, front), at(-wide, high, front)],
            skin,
        )


def tablet_screen(fit, points) -> None:
    top = points[:, 2].max()
    for name, x, y, front in (("frame", 0.0905, 0.0585, 0.0004), ("ipad_screen", 0.084, 0.054, 0.0008)):
        skin = material("black", (0.01, 0.01, 0.012), 0.2) if name == "frame" else glowing(name, 1.0)
        quad(
            fit,
            [(x, -y, top + front), (x, y, top + front), (-x, y, top + front), (-x, -y, top + front)],
            skin,
        )


LYING_TO_STANDING = ("+x", "+z", "-y")
SCANS = {
    "laptop": {"model": "Lenovo_Yoga_2_11", "axes": UP_FACING_CHAIR, "extra": laptop_screen},
    "ipad": {"model": "HP_1800_Tablet_8GB_7", "axes": LYING_TO_STANDING, "extra": tablet_screen},
    "mug": {
        "model": "ACE_Coffee_Mug_Kristen_16_oz_cup",
        "rough": 0.15,
        "keep": lambda kind, size: kind == "cylinder" and size[1] < 0.002,
    },
    "bowl": {"model": "Now_Designs_Bowl_Akita_Black", "rough": 0.15},
    "black_bowl": {"model": "Now_Designs_Bowl_Akita_Black", "rough": 0.15},
    "plate": {"model": "Threshold_Bistro_Ceramic_Dinner_Plate_Ruby_Ring", "rough": 0.15},
    "ramekin": {"model": "BIA_Porcelain_Ramekin_With_Glazed_Rim_35_45_oz_cup", "rough": 0.15},
    "utensil_cup": {"model": "BIA_Cordon_Bleu_White_Porcelain_Utensil_Holder_900028", "rough": 0.18},
    "pill_bottle": {"model": "LTyrosine"},
    "mouse": {
        "model": "Razer_Abyssus_Ambidextrous_Gaming_Mouse",
        "axes": ("-y", "+x", "+z"),
        "change": without(lambda x, y, z: y > 3.6),
    },
    "calculator": {"model": "calculator_classwiz", "axes": UP_FACING_CHAIR},
    "apple": {"model": "food_apple_01"},
    "stapler": {"model": "vintage_stapler"},
    "glasses": {"model": "round_spectacles", "axes": ("-x", "-y", "+z"), "change": folded},
    "notebook": {"model": "binder_notebook", "part": "closed", "axes": ("+z", "-x", "-y")},
    "tape_measure": {
        "model": "measuring_tape_01",
        "axes": UP_FACING_CHAIR,
        "change": without(lambda x, y, z: (y > 4.6) & (abs(x) < 0.5)),
    },
    "sticky_notes": {"model": "office_notepads", "part": "sticky_stack"},
    "pencil_cup": {"model": "stationery_supplies", "part": "pencilcup"},
    "eraser": {"model": "stationery_supplies", "part": "eraser"},
    "pencil": {
        "model": "stationery_supplies",
        "part": "pencil_new_a",
        "axes": ("+z", "+y", "-x"),
        "tip": True,
    },
    "blue_pen": {"model": "stationery_supplies", "part": "pen_blue", "axes": ("+z", "+y", "-x"), "tip": True},
    "red_pen": {"model": "stationery_supplies", "part": "pen_red", "axes": ("+z", "+y", "-x"), "tip": True},
    "fork": {"model": "cutlery", "part": "fork", "colour": (0.75, 0.75, 0.77), "rough": 0.16, "metal": 1.0},
    "spoon": {
        "model": "cutlery",
        "part": "spooon",
        "colour": (0.75, 0.75, 0.77),
        "rough": 0.16,
        "metal": 1.0,
    },
    "knife": {"model": "cutlery", "part": "knife", "colour": (0.75, 0.75, 0.77), "rough": 0.16, "metal": 1.0},
    "trash_bin": {"model": "Hefty_Waste_Basket_Decorative_Bronze_85_liter"},
    "dish_tub": {"model": "Curver_Storage_Bin_Black_Small"},
}


# --- materials ----------------------------------------------------------------------------------


def material(
    name, colour=(0.8, 0.8, 0.8), rough=0.45, metal=0.0, coat=0.0, picture=None, bumps=None, clear=0.0
):
    """`bumps` is (scale, depth in metres, kind): 'NOISE' for leather and paper, 'VORONOI' for creased foil."""
    known = bpy.data.materials.get(name)
    if known:
        return known
    made = bpy.data.materials.new(name)
    made.use_nodes = True
    nodes, links = made.node_tree.nodes, made.node_tree.links
    skin = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    skin.inputs["Base Color"].default_value = (*colour, 1)
    skin.inputs["Roughness"].default_value, skin.inputs["Metallic"].default_value = rough, metal
    skin.inputs["Coat Weight"].default_value, skin.inputs["Transmission Weight"].default_value = coat, clear
    if picture is not None:
        image = nodes.new("ShaderNodeTexImage")
        image.image = picture if not isinstance(picture, str) else label(picture)
        image.extension = "EXTEND"
        links.new(image.outputs["Color"], skin.inputs["Base Color"])
    if bumps:
        scale, deep, kind = bumps
        where, bump = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeBump")
        pattern = nodes.new("ShaderNodeTexVoronoi" if kind == "VORONOI" else "ShaderNodeTexNoise")
        pattern.inputs["Scale"].default_value = scale
        links.new(where.outputs["Object"], pattern.inputs["Vector"])
        links.new(pattern.outputs[0], bump.inputs["Height"])
        bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 1.0, deep
        links.new(bump.outputs["Normal"], skin.inputs["Normal"])
    return made


def label(name: str):
    return bpy.data.images.load(str(MODELS / "labels" / f"{name}.png"), check_existing=True)


def glowing(name: str, strength: float):
    """A screen that is on."""
    made = material(f"screen_{name}", (0.0, 0.0, 0.0), 0.12, picture=name)
    nodes, links = made.node_tree.nodes, made.node_tree.links
    skin = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    image = next(node for node in nodes if node.type == "TEX_IMAGE")
    for link in list(skin.inputs["Base Color"].links):
        links.remove(link)
    links.new(image.outputs["Color"], skin.inputs["Emission Color"])
    skin.inputs["Emission Strength"].default_value = strength
    return made


# --- building -----------------------------------------------------------------------------------


def quad(parent, points, skin) -> None:
    """A flat piece with a picture. The points go anticlockwise, from the picture's bottom left."""
    mesh = bpy.data.meshes.new("quad")
    mesh.from_pydata(points, [], [(0, 1, 2, 3)])
    layer = mesh.uv_layers.new()
    for corner, uv in zip(layer.data, ((0, 0), (1, 0), (1, 1), (0, 1)), strict=True):
        corner.uv = uv
    mesh.materials.append(skin)
    thing = bpy.data.objects.new("quad", mesh)
    bpy.context.scene.collection.objects.link(thing)
    thing.parent = parent


class Maker:
    """Builds pieces that hang on one body, in that body's own frame and in metres."""

    def __init__(self, holder, name: str):
        self.holder, self.name = holder, name

    def _add(self, mesh, skin, at=(0, 0, 0)):
        mesh.materials.append(skin)
        thing = bpy.data.objects.new(self.name, mesh)
        bpy.context.scene.collection.objects.link(thing)
        thing.parent, thing.location = self.holder, at
        return thing

    def block(self, low, high, skin, round_by: float = 0.001, steps: int = 4):
        """A box between two corners, with round edges."""
        low, high = Vector(low), Vector(high)
        size = high - low
        shape = bmesh.new()
        bmesh.ops.create_cube(shape, size=1.0)
        bmesh.ops.scale(shape, vec=size, verts=shape.verts)
        mesh = bpy.data.meshes.new("block")
        shape.to_mesh(mesh)
        shape.free()
        mesh.shade_smooth()
        thing = self._add(mesh, skin, (low + high) / 2)
        edge = thing.modifiers.new("edge", "BEVEL")
        edge.width, edge.segments = min(round_by, 0.49 * min(size)), steps
        edge.limit_method = "NONE"
        thing.modifiers.new("even", "WEIGHTED_NORMAL")
        return thing

    def turned(self, outline, skin, steps: int = 96):
        """Something round, from its outline as (radius, height) from the bottom up."""
        angles = np.linspace(0, 2 * np.pi, steps, endpoint=False)
        points = [(r * math.cos(a), r * math.sin(a), z) for r, z in outline for a in angles]
        faces = [
            (
                i * steps + j,
                i * steps + (j + 1) % steps,
                (i + 1) * steps + (j + 1) % steps,
                (i + 1) * steps + j,
            )
            for i in range(len(outline) - 1)
            for j in range(steps)
        ]
        mesh = bpy.data.meshes.new("turned")
        mesh.from_pydata(points, [], faces)
        shape = bmesh.new()
        shape.from_mesh(mesh)
        for edge in shape.edges:
            edge.smooth = len(edge.link_faces) == 2 and edge.calc_face_angle(0.0) < math.radians(38)
        for face in shape.faces:
            face.smooth = True
        shape.to_mesh(mesh)
        shape.free()
        return self._add(mesh, skin)

    def wrapped(
        self, radius: float, low: float, high: float, skin, steps: int = 96, start: float = 0.0
    ) -> None:
        """A label around something round."""
        angles = np.linspace(0, 2 * np.pi, steps + 1) + start
        points = [(radius * math.cos(a), radius * math.sin(a), z) for z in (low, high) for a in angles]
        faces = [(j, j + 1, steps + 2 + j, steps + 1 + j) for j in range(steps)]
        mesh = bpy.data.meshes.new("label")
        mesh.from_pydata(points, [], faces)
        layer = mesh.uv_layers.new()
        for j in range(steps):
            for k, (u, v) in enumerate(((j, 0), (j + 1, 0), (j + 1, 1), (j, 1))):
                layer.data[4 * j + k].uv = (u / steps, v)
        mesh.shade_smooth()
        self._add(mesh, skin)

    def face(self, middle, right, up, skin) -> None:
        """A flat label. `right` and `up` run from its middle to its edges."""
        m, r, u = Vector(middle), Vector(right), Vector(up)
        quad(self.holder, [m - r - u, m + r - u, m + r + u, m - r + u], skin)


def book(make: Maker, box) -> None:
    """Standing on its spine: the front cover on the -y side, the top of the page at the -x end."""
    (x0, y0, _), (x1, y1, z1) = box
    y0, board, name = y0 + 0.0008, 0.0026, make.name
    paper = pages()
    cloth = material(f"{name}_cloth", picture=f"{name}_cover", rough=0.38, coat=0.25)
    make.block((x0 + 0.004, y0 + board, 0.002), (x1 - 0.004, y1 - board, z1 - 0.005), paper, 0.0006)
    back = material(f"{name}_back", BOOK_COLOURS[name], 0.38, coat=0.25)
    make.block((x0, y0, 0.0006), (x1, y0 + board, z1), back, 0.0008)
    make.block((x0, y1 - board, 0.0006), (x1, y1, z1), back, 0.0008)
    make.block((x0, y0, 0), (x1, y1, board), back, 0.0012)
    middle = (x0 + x1) / 2
    make.face((middle, y0 - 0.0002, z1 / 2), (0, 0, z1 / 2 - 0.0006), (-(x1 - x0) / 2 + 0.0006, 0, 0), cloth)
    spine = material(f"{name}_spine", picture=f"{name}_spine", rough=0.38, coat=0.25)
    thick = (y1 - y0) / 2
    make.face((middle, (y0 + y1) / 2, -0.0002), ((x1 - x0) / 2 - 0.001, 0, 0), (0, -thick + 0.001, 0), spine)


BOOK_COLOURS = {
    "linear_algebra": (0.005, 0.013, 0.055), "calculus": (0.42, 0.035, 0.015), "physics": (0.004, 0.075, 0.09),
    "textbook": (0.24, 0.01, 0.02), "novel": (0.013, 0.09, 0.065), "cookbook": (0.62, 0.18, 0.03),
}  # fmt: skip


def pages():
    """The edge of a block of paper: thin lines."""
    known = bpy.data.materials.get("pages")
    if known:
        return known
    made = material("pages", (0.80, 0.76, 0.66), 0.85)
    nodes, links = made.node_tree.nodes, made.node_tree.links
    skin = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    where, stretch = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeMapping")
    stretch.inputs["Scale"].default_value = (2.0, 2600.0, 2.0)
    lines, ramp = nodes.new("ShaderNodeTexNoise"), nodes.new("ShaderNodeValToRGB")
    lines.inputs["Scale"].default_value = 1.0
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.35, 0.6
    ramp.color_ramp.elements[0].color = (0.50, 0.46, 0.38, 1)
    ramp.color_ramp.elements[1].color = (0.84, 0.80, 0.70, 1)
    links.new(where.outputs["Object"], stretch.inputs["Vector"])
    links.new(stretch.outputs["Vector"], lines.inputs["Vector"])
    links.new(lines.outputs[0], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], skin.inputs["Base Color"])
    return made


def aluminium():
    return material("aluminium", (0.80, 0.81, 0.82), 0.22, 1.0)


def can(make: Maker, box) -> None:
    r, h, neck = 0.033, box[1].z, 0.0265
    make.turned(
        [(0, 0.004), (0.020, 0.003), (0.0245, 0), (0.0265, 0.001), (r - 0.001, 0.010), (r, 0.014), (r, h - 0.020),
         (r - 0.001, h - 0.015), (neck, h - 0.003), (neck + 0.0008, h - 0.001), (neck, h), (neck - 0.0015, h - 0.001),
         (neck - 0.0025, h - 0.006), (0, h - 0.005)],
        aluminium(),
    )  # fmt: skip
    make.wrapped(r + 0.0002, 0.0125, h - 0.0185, material("can_print", rough=0.24, metal=0.55, picture="can"))
    for k, r1 in enumerate((0.0075, 0.0035)):  # the tab and the opening
        z = h - 0.0045 + 0.0006 * k
        ring = make.turned(
            [(0, z), (r1, z), (r1, z + 0.0008), (0, z + 0.0008)], aluminium() if k == 0 else dark()
        )
        ring.location.x = 0.006 - 0.018 * k


def dark():
    return material("dark", (0.012, 0.012, 0.014), 0.35)


def water_bottle(make: Maker, box) -> None:
    r, h = 0.034, box[1].z
    paint = material("bottle", (0.014, 0.115, 0.15), 0.36, 0.25, bumps=(2200, 0.00006, "NOISE"))
    shoulder = [
        (r * (0.62 + 0.38 * math.cos(t)), 0.150 + 0.026 * math.sin(t)) for t in np.linspace(0, np.pi / 2, 12)
    ]
    make.turned(
        [(0, 0), (r - 0.003, 0), (r - 0.0008, 0.0012), (r, 0.004), *shoulder, (0.0185, 0.1765), (0, 0.1765)],
        paint,
    )
    make.turned([(0.0190, 0.1755), (0.0205, 0.1755), (0.0205, 0.1790), (0.0190, 0.1790)], aluminium())
    cap = [(0.0, 0.1785), (0.0205, 0.1785), (0.0210, 0.1800), (0.0210, h - 0.003), (0.0195, h), (0, h)]
    make.turned(cap, material("bottle_cap", (0.015, 0.016, 0.018), 0.5))
    for a in np.linspace(0, 2 * np.pi, 30, endpoint=False):  # grooves to grip
        x, y = 0.0209 * math.cos(a), 0.0209 * math.sin(a)
        make.block((x - 0.0007, y - 0.0007, 0.182), (x + 0.0007, y + 0.0007, h - 0.004), dark(), 0.0005, 2)


def phone(make: Maker, box) -> None:
    (x0, y0, _), (x1, y1, z1) = box
    top = z1 - 0.0006
    make.block((x0, y0, 0), (x1, y1, top), material("phone_case", (0.025, 0.05, 0.09), 0.55), 0.004, 6)
    make.block((x0 + 0.003, y0 + 0.003, 0.004), (x1 - 0.003, y1 - 0.003, top + 0.0003), material("glass", (0.004, 0.004, 0.005), 0.05, coat=1.0), 0.0025, 6)  # fmt: skip
    make.face((0, 0, top + 0.0005), (0, y1 - 0.0052, 0), (x0 + 0.0052, 0, 0), glowing("phone_screen", 1.0))
    lens = make.turned([(0, 0), (0.0022, 0), (0.0022, 0.0002), (0, 0.0002)], dark())
    lens.location = (x0 + 0.0105, 0, top + 0.0006)


def remote(make: Maker, box) -> None:
    (x0, y0, _), (x1, y1, z1) = box
    make.block((x0, y0, 0), (x1, y1, z1 - 0.0015), material("remote", (0.012, 0.012, 0.014), 0.42), 0.006, 6)
    top, rubber = z1 - 0.0018, material("rubber", (0.10, 0.10, 0.11), 0.7)

    def key(x, y, r, skin):
        made = make.turned([(0, 0.0016), (r * 0.8, 0.0016), (r, 0.0010), (r, 0), (0, 0)][::-1], skin, 32)
        made.location = (x, y, top)

    key(-0.072, 0.012, 0.0045, material("red_key", (0.45, 0.02, 0.02), 0.5))
    key(-0.072, -0.012, 0.0040, rubber)
    key(-0.022, 0, 0.0145, rubber)
    key(-0.022, 0, 0.0062, material("ok_key", (0.30, 0.30, 0.32), 0.4))
    for x in (0.004, 0.018, 0.032, 0.046, 0.060):
        for y in (-0.012, 0, 0.012):
            key(x, y, 0.0040, rubber)
    for y, colour in ((-0.012, (0.02, 0.25, 0.05)), (0, (0.02, 0.08, 0.40)), (0.012, (0.45, 0.30, 0.02))):
        key(-0.052, y, 0.0036, material(f"key_{y}", colour, 0.5))


def wallet(make: Maker, box) -> None:
    (x0, y0, _), (x1, y1, z1) = box
    leather = material("leather", (0.105, 0.042, 0.018), 0.50, coat=0.1, bumps=(900, 0.00035, "NOISE"))
    seam = material("thread", (0.42, 0.28, 0.14), 0.8)
    make.block((x0, y0, 0.0002), (x1, y1, z1 * 0.46), leather, 0.0030, 6)
    make.block((x0, y0, z1 * 0.54), (x1, y1, z1), leather, 0.0030, 6)
    make.block((x0, y1 - 0.007, 0.001), (x1, y1, z1 - 0.001), leather, 0.0068, 8)  # the fold
    make.block((x0 + 0.004, y0 + 0.0012, z1 * 0.46), (x1 - 0.004, y1 - 0.003, z1 * 0.54), material("notes", (0.35, 0.48, 0.36), 0.9), 0.0002)  # fmt: skip
    for x in np.arange(x0 + 0.006, x1 - 0.005, 0.0042):
        make.block((x, y0 + 0.0030, z1 - 0.0004), (x + 0.0026, y0 + 0.0037, z1 + 0.0002), seam, 0.0002, 1)
    for y in np.arange(y0 + 0.006, y1 - 0.010, 0.0042):
        for x in (x0 + 0.0030, x1 - 0.0037):
            make.block((x, y, z1 - 0.0004), (x + 0.0007, y + 0.0026, z1 + 0.0002), seam, 0.0002, 1)


def earbuds(make: Maker, box) -> None:
    (x0, y0, _), (x1, y1, z1) = box
    white = material("earbuds", (0.86, 0.86, 0.85), 0.14, coat=0.6)
    lid = y0 + 0.66 * (y1 - y0)
    make.block((x0, y0, 0), (x1, y1, z1), white, z1 * 0.49, 12)
    make.block((x0 + 0.0008, lid, 0.0011), (x1 - 0.0008, lid + 0.0004, z1 - 0.0004), material("seam", (0.30, 0.30, 0.30), 0.6), 0.0001, 1)  # fmt: skip
    light = make.turned(
        [(0, 0), (0.0011, 0), (0.0011, 0.0002), (0, 0.0002)], material("led", (0.05, 0.6, 0.12), 0.4), 24
    )
    light.location = (0, -0.002, z1)


def gum(make: Maker, box) -> None:
    (x0, y0, _), (x1, y1, z1) = box
    make.block((x0, y0, 0), (x1, y1, z1), material("gum_card", (0.008, 0.21, 0.13), 0.35, coat=0.3), 0.0008)
    print_ = material("gum_print", picture="gum", rough=0.32, coat=0.3)
    make.face((0, 0, z1 + 0.0002), (x1 - 0.0008, 0, 0), (0, y1 - 0.0008, 0), print_)
    make.face((0, y0 - 0.0002, z1 / 2), (x1 - 0.0008, 0, 0), (0, 0, z1 / 2 - 0.0008), print_)
    make.face((0, y1 + 0.0002, z1 / 2), (-x1 + 0.0008, 0, 0), (0, 0, z1 / 2 - 0.0008), print_)


def cookies(make: Maker, box) -> None:
    (x0, y0, _), (x1, y1, z1) = box
    make.block(
        (x0, y0, 0), (x1, y1, z1), material("cookie_card", (0.30, 0.006, 0.012), 0.35, coat=0.3), 0.0010
    )
    top, side = (material(name, picture=name, rough=0.32, coat=0.3) for name in ("cookies", "cookies_side"))
    make.face((0, 0, z1 + 0.0002), (x1 - 0.0008, 0, 0), (0, y1 - 0.0008, 0), top)
    make.face((0, y0 - 0.0002, z1 / 2), (x1 - 0.0008, 0, 0), (0, 0, z1 / 2 - 0.0008), side)
    make.face((0, y1 + 0.0002, z1 / 2), (-x1 + 0.0008, 0, 0), (0, 0, z1 / 2 - 0.0008), side)


def charger(make: Maker, box):
    half, z1 = 0.026, box[1].z
    make.block(
        (-half, -half, 0),
        (half, half, z1),
        material("charger", (0.84, 0.84, 0.83), 0.20, coat=0.5),
        0.0035,
        8,
    )
    make.block(
        (-half - 0.0003, -0.0045, z1 / 2 - 0.0014),
        (-half + 0.001, 0.0045, z1 / 2 + 0.0014),
        dark(),
        0.0013,
        4,
    )
    return lambda kind, size: size[1] < 0.001  # its pins are the ones that really go in


def candle(make: Maker, box) -> None:
    r, h = 0.036, box[1].z
    make.turned(
        [(0, 0), (r - 0.002, 0), (r, 0.002), (r, h - 0.0008), (r - 0.0008, h), (r - 0.0022, h), (r - 0.003, h - 0.001), (r - 0.003, 0.006), (0, 0.006)],
        material("candle_glass", (0.50, 0.27, 0.19), 0.10, coat=0.6),
    )  # fmt: skip
    make.turned(
        [(0, 0.0655), (0.010, 0.0650), (r - 0.0045, 0.0660), (r - 0.0032, 0.0675)],
        material("wax", (0.86, 0.79, 0.66), 0.45),
    )
    wick = make.turned(
        [(0.0008, 0.060), (0.0008, 0.076), (0, 0.0765)], material("wick", (0.02, 0.018, 0.016), 0.9), 12
    )
    wick.rotation_euler = (0.03, 0.05, 0)
    make.wrapped(r + 0.0002, 0.018, 0.052, material("candle_label", picture="candle", rough=0.7))


def lip_balm(make: Maker, box) -> None:
    r, h = 0.0085, box[1].z
    plastic = material("balm", (0.01, 0.23, 0.19), 0.3, coat=0.3)
    make.turned([(0, 0), (r - 0.0006, 0), (r, 0.0006), (r, h - 0.022), (0, h - 0.022)], plastic, 48)
    make.turned([(0, h - 0.0216), (r, h - 0.0216), (r, h - 0.001), (r - 0.001, h), (0, h)], material("balm_cap", (0.86, 0.86, 0.84), 0.3), 48)  # fmt: skip
    make.wrapped(
        r + 0.0001, 0.005, h - 0.023, material("balm_print", picture="lip_balm", rough=0.3, coat=0.3), 48
    )


def camera(make: Maker, box) -> None:
    length, thick, h = 0.0575, 0.018, 0.066
    grip = material("grip", (0.012, 0.012, 0.013), 0.62, bumps=(1500, 0.0004, "NOISE"))
    silver = material("camera_metal", (0.55, 0.55, 0.56), 0.30, 1.0)
    make.block((-length, -thick, 0.001), (length, thick, h - 0.013), grip, 0.007, 8)
    make.block((-length, -thick, h - 0.0145), (length, thick, h), silver, 0.0055, 8)
    make.block((-length, -thick, 0), (length, thick, 0.006), silver, 0.0050, 8)
    make.block((-0.012, -0.010, h - 0.001), (0.014, 0.012, h + 0.0035), silver, 0.002)
    make.block((0.026, thick - 0.0015, h - 0.0115), (0.042, thick + 0.0006, h - 0.0035), dark(), 0.0006)
    for x, r, high, skin in ((-0.040, 0.0075, 0.006, silver), (-0.040, 0.0045, 0.0068, material("red_key", (0.45, 0.02, 0.02), 0.5)), (0.040, 0.0100, 0.0055, silver)):  # fmt: skip
        made = make.turned([(0, 0), (r, 0), (r, high - 0.0008), (r - 0.0008, high), (0, high)], skin, 48)
        made.location = (x, 0, h - 0.0005)
    lens = (
        Vector((0.008 - 0.022, thick - 0.0005, 0.029 - 0.022)),
        Vector((0.008 + 0.022, 0.0325, 0.029 + 0.022)),
    )
    scan(make.holder, lens, "Nikon_1_AW1_w11275mm_Lens_Silver", axes=("+x", "-z", "+y"))


def foil(name: str, flat: tuple[int, int]):
    """Keeps the shape that is there, and prints on it from the front."""

    def dressed(make: Maker, box):
        skin = material(
            f"{name}_foil",
            rough=0.27,
            metal=0.45,
            picture=name,
            bumps=(130 if name == "chip_bag" else 230, 0.0016, "NOISE"),
        )
        low, size, behind = box[0], box[1] - box[0], 3 - sum(flat)
        for thing in make.holder.children:
            if thing.type != "MESH":
                continue
            mesh = thing.data
            mesh.transform(thing.matrix_basis)  # so that the print can be placed in the body's own frame
            thing.matrix_basis = Matrix()
            layer = (mesh.uv_layers.active or mesh.uv_layers.new()).data
            for face in mesh.polygons:
                back = (
                    flat == (0, 2) and face.normal[behind] > 0
                )  # printed on both sides, and readable on both
                for corner in face.loop_indices:
                    point = mesh.vertices[mesh.loops[corner].vertex_index].co
                    u, v = ((point[k] - low[k]) / size[k] for k in flat)
                    layer[corner].uv = (1 - u if back else u, v)
            mesh.materials.clear()
            mesh.materials.append(skin)
        return lambda kind, size: kind == "mesh"

    return dressed


def paper_ball(make: Maker, box):
    """The shape that is there, with many more creases."""
    skin = material("paper", (0.86, 0.85, 0.82), 0.9, bumps=(95, 0.004, "VORONOI"))
    for thing in list(make.holder.children):
        if thing.type != "MESH":
            continue
        thing.data.materials.clear()
        thing.data.materials.append(skin)
        thing.data.shade_flat()
    return lambda kind, size: True


MADE = {
    **dict.fromkeys(BOOK_COLOURS, book),
    "can": can, "water_bottle": water_bottle, "phone": phone, "remote": remote, "wallet": wallet, "earbuds": earbuds,
    "gum": gum, "cookie_box": cookies, "charger": charger, "candle": candle, "lip_balm": lip_balm, "camera": camera,
    "chip_bag": foil("chip_bag", (0, 2)), "wrapper": foil("wrapper", (0, 1)), "paper_ball": paper_ball,
}  # fmt: skip
