"""Draw photos of made-up chess sets with Blender: every picture has another board, other
pieces, another table or floor, other light and another camera. Only for training.

Runs in its own environment with `pip install bpy==5.3.1` (Python 3.13), not in the project's.
First run scripts/get_3d_material.py and scripts/draw_positions.py.

    <blender env>/bin/python scripts/draw_3d_boards.py --first 100 --count 3000

The first 100 of these are kept for checking, the rest is for training.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy  # first: it makes the two below findable
import bmesh
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent
MATERIAL, OUT = ROOT / "data" / "blender", ROOT / "data" / "drawn3d"
HEIGHTS = {"p": 0.95, "r": 1.05, "n": 1.2, "b": 1.38, "q": 1.6, "k": 1.8}  # in squares
WIDTHS = {"p": 0.27, "r": 0.31, "n": 0.32, "b": 0.31, "q": 0.36, "k": 0.37}


# ---- materials

def rgb(rng, hue=None, sat=(0, 1), val=(0, 1)):
    import colorsys
    h = rng.random() if hue is None else rng.uniform(*hue)
    return (*colorsys.hsv_to_rgb(h % 1, rng.uniform(*sat), rng.uniform(*val)), 1)


def paint(name, colour, rough=0.5, image=None, scale=1.0, strength=1.0, turn=0.0, metal=0.0):
    """A plain colour, or a picture tinted with that colour."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    skin = nodes["Principled BSDF"]
    skin.inputs["Roughness"].default_value = rough
    skin.inputs["Metallic"].default_value = metal
    skin.inputs["Base Color"].default_value = colour
    if image is not None:
        where, place, tex = (nodes.new("ShaderNodeNewGeometry"), nodes.new("ShaderNodeMapping"),
                             nodes.new("ShaderNodeTexImage"))
        tex.image = bpy.data.images.load(str(image), check_existing=True)
        place.inputs["Scale"].default_value = (scale,) * 3
        place.inputs["Rotation"].default_value = (0, 0, turn)
        mix = nodes.new("ShaderNodeMix")
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        mix.inputs[0].default_value = strength
        mix.inputs[6].default_value = colour
        links.new(where.outputs["Position"], place.inputs["Vector"])
        links.new(place.outputs["Vector"], tex.inputs["Vector"])
        links.new(tex.outputs["Color"], mix.inputs[7])
        links.new(mix.outputs[2], skin.inputs["Base Color"])
    return mat


def add(name, mesh, mats, at=(0, 0, 0), turn=0.0, scale=(1, 1, 1)):
    thing = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(thing)
    for m in mats or ():
        mesh.materials.append(m)
    thing.location, thing.rotation_euler, thing.scale = at, (0, 0, turn), scale
    return thing


def box(name, x0, y0, x1, y1, z0, z1, mat):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return add(name, mesh, [mat], ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
               scale=(x1 - x0, y1 - y0, z1 - z0))


# ---- pieces

def turned(points, steps=28):
    """A mesh from a side line (radius, height), as on a lathe."""
    points = np.array(points, float)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    fine = np.union1d(along, np.linspace(0, along[-1], 44))
    line = np.column_stack([np.interp(fine, along, points[:, k]) for k in (0, 1)])
    line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    bm = bmesh.new()
    rings = [[bm.verts.new((r * math.cos(a), r * math.sin(a), z))
              for a in np.arange(steps) * 2 * math.pi / steps] for r, z in np.maximum(line, (1e-3, 0))]
    for low, high in zip(rings, rings[1:]):
        for k in range(steps):
            bm.faces.new((low[k], low[(k + 1) % steps], high[(k + 1) % steps], high[k]))
    bm.faces.new(rings[-1])
    return bm


def lump(bm, size, at):
    """Add a box to a mesh."""
    made = bmesh.ops.create_cube(bm, size=1)["verts"]
    for v in made:
        v.co = Vector((v.co.x * size[0] + at[0], v.co.y * size[1] + at[1], v.co.z * size[2] + at[2]))


def ball(bm, radius, at):
    made = bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=8, radius=radius)["verts"]
    for v in made:
        v.co += Vector(at)


HORSE = np.array([(-.30, .0), (-.36, .16), (-.34, .36), (-.24, .56), (-.12, .74), (-.06, .86), (-.02, 1.0),
                  (.05, .88), (.16, .82), (.30, .68), (.46, .52), (.50, .42), (.42, .34), (.30, .38),
                  (.16, .42), (.08, .38), (.14, .24), (.26, .10), (.30, .0)])


def make_set(rng):
    """Six meshes that belong together."""
    tall, wide = rng.uniform(0.75, 1.12), rng.uniform(0.85, 1.15)
    neck, foot, collar = rng.uniform(0.34, 0.6), rng.uniform(0.05, 0.13), rng.uniform(0.5, 0.85)
    rings, belly = int(rng.integers(1, 4)), rng.uniform(0.0, 0.12)
    ball_size, crown = rng.uniform(0.5, 0.72), rng.uniform(0.55, 0.85)
    out = {}
    for kind in "prnbqk":
        h, r = HEIGHTS[kind] * tall * rng.uniform(0.94, 1.06), WIDTHS[kind] * wide
        base = [(0, 0), (r, 0), (r, foot * .6), (r * .93, foot), (r * .78, foot * 1.25), (r * .8, foot * 1.6)]
        top = {"p": .60, "r": .66, "n": .24, "b": .62, "q": .70, "k": .70}[kind] * h
        if kind != "n":
            for t in np.linspace(0.15, 1, 7):  # the body gets thinner on the way up
                at = foot * 1.6 + (top - foot * 1.6) * t
                base.append((r * (neck + (0.76 - neck) * (1 - t) ** 2.2 + belly * math.sin(math.pi * t)), at))
            for k in range(rings if kind != "r" else 1):
                z = top + k * 0.05
                base += [(r * collar * (1 - .12 * k), z), (r * collar * (1 - .12 * k), z + .028),
                         (r * neck * 1.02, z + .045)]
            top += (rings if kind != "r" else 1) * 0.05
        rest = h - top
        if kind == "p":
            b = min(rest / 1.75, r * ball_size)
            base += [(b * math.sin(a), top + b * .85 - b * math.cos(a)) for a in np.linspace(.6, math.pi, 10)]
        elif kind == "r":
            base += [(r * .74, top + rest * .2), (r * .78, h), (r * .52, h), (r * .5, h - .07), (0, h - .07)]
        elif kind == "b":
            b = r * rng.uniform(.52, .68)
            base += [(b * .75, top + rest * .06), (b, top + rest * .3), (b * .82, top + rest * .55),
                     (b * .36, top + rest * .8), (b * .12, top + rest * .86), (b * .26, top + rest * .93), (0, h)]
        elif kind == "q":
            base += [(r * neck, top), (r * crown, top + rest * .72), (r * crown * .8, top + rest * .74),
                     (r * .3, top + rest * .82), (r * .1, top + rest * .84), (r * .16, top + rest * .93), (0, h)]
        elif kind == "k":
            base += [(r * neck, top), (r * crown * .88, top + rest * .52), (r * crown * .7, top + rest * .56),
                     (r * .12, top + rest * .66), (0, top + rest * .68)]
        else:
            base += [(r * .8, top * .8), (r * .72, top), (0, top)]
        bm = turned(base)
        if kind == "r":
            for a in np.arange(int(rng.integers(4, 7))) * 2 * math.pi / 5:
                lump(bm, (r * .3, r * .3, .08), (r * .64 * math.cos(a), r * .64 * math.sin(a), h + .03))
        elif kind == "q":
            count = int(rng.integers(6, 10))
            for a in np.arange(count) * 2 * math.pi / count:
                ball(bm, r * .13, (r * crown * .88 * math.cos(a), r * crown * .88 * math.sin(a), top + rest * .75))
        elif kind == "k":
            t = rng.uniform(.045, .07)
            lump(bm, (t, t, rest * .4), (0, 0, h - rest * .18))
            lump(bm, (t * 3.2, t, t), (0, 0, h - rest * .14))
        elif kind == "n":
            shape = HORSE * (r * rng.uniform(1.7, 2.1), rest) + rng.normal(0, .008, HORSE.shape) + (0, top * .95)
            thick = r * rng.uniform(.55, .85)
            sides = [[bm.verts.new((x, y * thick / 2 * (1.15 - .5 * (z - top) / rest), z)) for x, z in shape]
                     for y in (-1, 1)]
            bm.faces.new(sides[0])
            bm.faces.new(sides[1][::-1])
            for k in range(len(shape)):
                n = (k + 1) % len(shape)
                bm.faces.new((sides[0][n], sides[0][k], sides[1][k], sides[1][n]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(kind)
        bm.to_mesh(mesh)
        bm.free()
        mesh.shade_smooth()
        mesh.set_sharp_from_angle(angle=math.radians(50))
        out[kind] = mesh
    return out


def scanned_set(rng):
    """The Staunton set from Poly Haven (CC0), stretched a little."""
    kinds = {"pawn": "p", "rook": "r", "castle": "r", "knight": "n", "bishop": "b", "queen": "q", "king": "k"}
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(next(MATERIAL.glob("chess_set/*.gltf"))))
    out, tall = {}, rng.uniform(0.8, 1.15)
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        kind = next((k for word, k in kinds.items() if word in o.name.lower()), None)
        if o.type != "MESH" or kind is None or kind in out or "white" not in o.name.lower():
            continue
        mesh = o.data.copy()
        spots = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", spots)
        spots = spots.reshape(-1, 3)
        low, high = spots.min(0), spots.max(0)
        spots = spots - ((low + high) / 2 * (1, 1, 0) + low * (0, 0, 1))
        spots *= HEIGHTS[kind] * tall / (high - low)[2]
        mesh.vertices.foreach_set("co", spots.ravel())
        out[kind] = mesh
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    if len(out) != 6:
        raise RuntimeError(f"the Poly Haven set has other names now, found only {sorted(out)}")
    return out


# ---- the scene

def piece_colours(rng, surfaces):
    style = rng.random()
    if style < .45:    # wood
        light, dark = rgb(rng, (.06, .12), (.25, .65), (.6, .95)), rgb(rng, (.0, .08), (.3, .85), (.02, .22))
    elif style < .85:  # plastic: cream or white against black
        light, dark = rgb(rng, (.08, .16), (0, .4), (.7, 1)), rgb(rng, (0, 1), (0, .3), (.004, .05))
    else:              # painted
        light, dark = rgb(rng, None, (0, .5), (.65, 1)), rgb(rng, None, (.4, 1), (.03, .25))
    rough, metal = rng.uniform(.12, .75), float(rng.random() < .04)
    grain = surfaces[rng.integers(len(surfaces))] if style < .45 and rng.random() < .5 else None
    return [paint(n, c, rough, grain, rng.uniform(.2, .8), .6, metal=metal)
            for n, c in (("light", light), ("dark", dark))]


def board_colours(rng):
    style = rng.random()
    if style < .4:     # wood
        return rgb(rng, (.07, .12), (.25, .65), (.5, .9)), rgb(rng, (.02, .09), (.45, .9), (.05, .32))
    if style < .7:     # black or grey and white
        return rgb(rng, (0, 1), (0, .15), (.6, 1)), rgb(rng, (0, 1), (0, .3), (.01, .2))
    return rgb(rng, None, (0, .35), (.6, 1)), rgb(rng, None, (.3, 1), (.04, .4))  # green, blue, red...


def make_board(rng, surfaces):
    light, dark = board_colours(rng)
    image = surfaces[rng.integers(len(surfaces))] if rng.random() < .5 else None
    rough, scale, turn = rng.uniform(.1, .9), rng.uniform(.08, .4), rng.uniform(0, 3)
    mats = [paint(n, c, rough, image, scale, rng.uniform(.3, .9), turn) for n, c in (("l", light), ("d", dark))]
    bm = bmesh.new()
    for col in range(8):
        for row in range(8):
            face = bm.faces.new([bm.verts.new((col + dx, 8 - row - dy, 0))
                                 for dx, dy in ((0, 1), (1, 1), (1, 0), (0, 0))])
            face.material_index = (row + col) % 2
    mesh = bpy.data.meshes.new("board")
    bm.to_mesh(mesh)
    bm.free()
    add("board", mesh, mats)
    rim, thick = rng.choice([0.03, rng.uniform(.1, .5), rng.uniform(.4, 1.3)], p=[.12, .4, .48]), rng.choice([.015, rng.uniform(.1, .7)])
    pick = rng.random()
    colour = light if pick < .35 else dark if pick < .65 else rgb(rng, None, (0, .8), (.02, .9))
    box("rim", -rim, -rim, 8 + rim, 8 + rim, -thick, -.004, paint("rim", colour, rough, image, scale, .6, turn))
    ink = paint("ink", dark if colour != dark else light, rough)
    if rim > .12 and rng.random() < .5:  # a thin line around the squares
        for far in [rng.uniform(.02, rim * .8)] + ([rng.uniform(.02, rim * .9)] if rng.random() < .4 else []):
            t = rng.uniform(.01, .05)
            for a in (-far, 8 + far):
                box("line", a - t, -far, a + t, 8 + far, -.01, -.002, ink)
                box("line", -far, a - t, 8 + far, a + t, -.01, -.002, ink)
    if rim > .3 and rng.random() < .6:  # letters and numbers
        size = min(rim * .7, rng.uniform(.25, .5))
        for k in range(8):
            for text, x, y in (("abcdefgh"[k], k + .5, -rim / 2), (str(k + 1), -rim / 2, k + .5),
                               ("abcdefgh"[k], k + .5, 8 + rim / 2), (str(k + 1), 8 + rim / 2, k + .5)):
                words = bpy.data.curves.new("text", "FONT")
                words.body, words.size, words.align_x, words.align_y = text, size, "CENTER", "CENTER"
                add("text", words, [ink], (x, y, -.002))
    if rng.random() < .3:  # folds in the middle
        gap, z = rng.uniform(.01, .035), .0015
        black = paint("fold", (.01, .01, .01, 1), .9)
        ends = (4 - gap, -rim, 4 + gap, 8 + rim) if rng.random() < .5 else (-rim, 4 - gap, 8 + rim, 4 + gap)
        box("fold", *ends, -.01, z, black)
    return rim, thick


def make_floor(rng, surfaces, depth):
    kind = rng.random()
    if kind < .65:
        tint = rgb(rng, None, (0, .3), (.6, 1))
        mat = paint("floor", tint, rng.uniform(.2, .9), surfaces[rng.integers(len(surfaces))],
                    rng.uniform(.03, .2), 1.0, rng.uniform(0, 3))
    else:
        mat = paint("floor", rgb(rng, None, (0, rng.choice([.15, .7])), (.02, .8)), rng.uniform(.15, .9))
        if kind > .8:  # tiles
            nodes, links = mat.node_tree.nodes, mat.node_tree.links
            tiles, where, place = (nodes.new("ShaderNodeTexBrick"), nodes.new("ShaderNodeNewGeometry"),
                                   nodes.new("ShaderNodeMapping"))
            side = rng.uniform(1.5, 9)
            colour = rgb(rng, None, (0, .3), (.3, 1))
            tiles.offset = rng.choice([0, .5])
            tiles.inputs["Color1"].default_value = colour
            tiles.inputs["Color2"].default_value = tuple(np.clip(np.array(colour) * rng.uniform(.8, 1.1), 0, 1))
            tiles.inputs["Mortar"].default_value = rgb(rng, None, (0, .2), (.05, .8))
            tiles.inputs["Scale"].default_value = 1
            tiles.inputs["Mortar Size"].default_value = rng.uniform(.03, .12)
            tiles.inputs["Brick Width"].default_value = side * rng.choice([1, 1, 2])
            tiles.inputs["Row Height"].default_value = side
            place.inputs["Rotation"].default_value = (0, 0, rng.uniform(0, 3))
            links.new(where.outputs["Position"], place.inputs["Vector"])
            links.new(place.outputs["Vector"], tiles.inputs["Vector"])
            links.new(tiles.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"])
    size = 60 if rng.random() < .6 else rng.uniform(1, 6)  # a floor, or a table with an edge
    box("floor", -size, -size, 8 + size, 8 + size, -depth - 1, -depth - .003, mat)


def make_clutter(rng, ready, rim, depth):
    for _ in range(int(rng.integers(0, 12)) if rng.random() < .5 else 0):  # taken pieces
        side, along, off = rng.integers(4), rng.uniform(-1, 9), rim + rng.uniform(.6, 2.5)
        x, y = [(along, -off), (along, 8 + off), (-off, along), (8 + off, along)][side]
        thing = add("taken", ready["pppprrnnbbqk"[rng.integers(12)], int(rng.integers(2))], None,
                    (x, y, -depth), rng.uniform(0, 6))
        if rng.random() < .4:
            thing.rotation_euler, thing.location.z = (math.pi / 2, 0, rng.uniform(0, 6)), -depth + .25
    for _ in range(int(rng.integers(0, 6))):  # books, cups, boxes
        angle, far = rng.uniform(0, 2 * math.pi), rng.uniform(8.5, 16) + rim
        x, y, w = 4 + far * math.cos(angle), 4 + far * math.sin(angle), rng.uniform(.5, 2.3)
        mat = paint("thing", rgb(rng), rng.uniform(.1, .9))
        thing = box("thing", x - w, y - rng.uniform(.3, 1) * w, x + w, y + w, -depth, -depth + rng.uniform(.1, 4), mat)
        thing.rotation_euler.z = rng.uniform(0, 3)


def make_light(rng, lights):
    world = bpy.data.worlds.new("world")
    bpy.context.scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    around, place, where = (nodes.new("ShaderNodeTexEnvironment"), nodes.new("ShaderNodeMapping"),
                            nodes.new("ShaderNodeTexCoord"))
    around.image = bpy.data.images.load(str(lights[rng.integers(len(lights))]), check_existing=True)
    place.inputs["Rotation"].default_value = (0, 0, rng.uniform(0, 6.3))
    links.new(where.outputs["Generated"], place.inputs["Vector"])
    links.new(place.outputs["Vector"], around.inputs["Vector"])
    links.new(around.outputs["Color"], nodes["Background"].inputs["Color"])
    nodes["Background"].inputs["Strength"].default_value = rng.uniform(.6, 1.2)
    if rng.random() < .75:  # a lamp or the sun, which throws shadows
        lamp = bpy.data.lights.new("lamp", "SUN")
        lamp.energy, lamp.angle = rng.uniform(.4, 2.6), rng.uniform(.005, .3)
        lamp.color = (1, rng.uniform(.8, 1), rng.uniform(.6, 1))
        add("lamp", lamp, None).rotation_euler = (rng.uniform(0, 1.1), 0, rng.uniform(0, 6.3))


def make_camera(rng, scene):
    """Any height from low to straight above. Tries until the whole board is in the picture."""
    lens = bpy.data.cameras.new("camera")
    camera = add("camera", lens, None)
    scene.camera = camera
    wide, high = [(1200, 900), (900, 1200), (1200, 1200), (1200, 676), (676, 1200)][rng.integers(5)]
    scene.render.resolution_x, scene.render.resolution_y = wide, high
    corners = [Vector(c) for c in ((0, 8, 0), (8, 8, 0), (8, 0, 0), (0, 0, 0))]
    while True:
        up = math.asin(rng.uniform(math.sin(math.radians(20)), 1)) if rng.random() < .8 else rng.uniform(1.3, 1.57)
        turn, far = rng.uniform(0, 2 * math.pi), rng.uniform(9, 26)
        lens.lens = lens.sensor_width * rng.uniform(.65, 1.2)
        aim = Vector((4 + rng.normal(0, .9), 4 + rng.normal(0, .9), 0))
        camera.location = aim + far * Vector((math.cos(up) * math.cos(turn), math.cos(up) * math.sin(turn), math.sin(up)))
        look = (aim - camera.location).to_track_quat("-Z", "Y").to_euler()
        look.rotate_axis("Z", rng.normal(0, .1) if up < 1.25 else rng.uniform(-3.2, 3.2))
        camera.rotation_euler = look
        bpy.context.view_layer.update()
        seen = [world_to_camera_view(scene, camera, c) for c in corners]
        spots = np.array([(s.x * wide, (1 - s.y) * high) for s in seen])
        size = np.ptp(spots, axis=0)
        margin = .015 * wide
        if (all(s.z > 0 for s in seen) and (spots > margin).all() and (spots < (wide - margin, high - margin)).all()
                and size.max() > .42 * min(wide, high)):
            return spots


def draw(number, placement):
    rng = np.random.default_rng((7, number))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 16
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 90
    scene.view_settings.view_transform = "AgX" if rng.random() < .5 else "Standard"
    surfaces, lights = sorted(MATERIAL.glob("surface/*.jpg")), [f for f in sorted(MATERIAL.glob("light/*.hdr"))
                                                               if f.stem != "ferndale_studio_06"]  # neon pink
    pieces = scanned_set(rng) if rng.random() < .3 else make_set(rng)
    mats = piece_colours(rng, surfaces)
    ready = {}
    for kind, mesh in pieces.items():
        for black in (0, 1):
            ready[kind, black] = mesh.copy()
            ready[kind, black].materials.clear()
            ready[kind, black].materials.append(mats[black])
    rim, depth = make_board(rng, surfaces)
    make_floor(rng, surfaces, depth)
    make_clutter(rng, ready, rim, depth)
    make_light(rng, lights)
    faces = rng.choice([0, math.pi / 2, rng.uniform(0, 6.3)])  # which way the knights look
    for row, line in enumerate(placement.split("/")):
        col = 0
        for c in line:
            if c.isdigit():
                col += int(c)
                continue
            black = int(c.islower())
            turn = (faces + math.pi * black + rng.normal(0, .3)) if c in "nN" else rng.uniform(0, 6.3)
            at = np.clip(rng.normal(0, .07, 2), -.17, .17)
            add("piece", ready[c.lower(), black], None, (col + .5 + at[0], 7.5 - row + at[1], .002), turn)
            col += 1
    spots = make_camera(rng, scene)
    scene.render.filepath = str(OUT / "small" / f"{number:05}.jpg")
    bpy.ops.render.render(write_still=True)
    names = ("top_left", "top_right", "bottom_right", "bottom_left")
    return {"id": f"{number:05}", "placement": placement,
            "corners": {n: [round(float(v), 2) for v in s] for n, s in zip(names, spots)}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=100)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--rest", type=float, default=0.0, help="seconds to wait after each picture")
    args = ap.parse_args()
    positions = json.loads((OUT / "positions.json").read_text())
    (OUT / "small").mkdir(parents=True, exist_ok=True)
    labels = OUT / "labels"
    labels.mkdir(exist_ok=True)
    for number in range(args.first, args.first + args.count):
        note = labels / f"{number:05}.json"
        if not note.exists():  # so a stopped run can continue
            note.write_text(json.dumps(draw(number, positions[number])))
            time.sleep(args.rest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
