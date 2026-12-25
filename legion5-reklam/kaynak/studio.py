"""Isik, kamera ve render yardimcilari (Cycles / CPU)."""
import math

import bpy
from mathutils import Vector


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup(w=1600, h=900, spp=16, bounces=4, threads=0, denoise=True, thr=0.03):
    sc = bpy.context.scene
    r = sc.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.use_persistent_data = True
    r.film_transparent = False
    r.filter_size = 1.3
    if threads:
        r.threads_mode, r.threads = "FIXED", threads
    c = sc.cycles
    c.device = "CPU"
    c.samples = spp
    c.use_adaptive_sampling = True
    c.adaptive_threshold = thr
    c.adaptive_min_samples = max(4, spp // 3)
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces = bounces, 2, 3
    c.transmission_bounces, c.volume_bounces, c.transparent_max_bounces = 2, 0, 4
    c.caustics_reflective = c.caustics_refractive = False
    c.blur_glossy = 0.6
    c.sample_clamp_indirect = 3.0
    c.sample_clamp_direct = 0.0
    c.use_denoising = denoise
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.denoising_prefilter = "FAST"
    c.seed = 7
    v = sc.view_settings
    v.view_transform = "Raw"        # renk islemesi kurguda yapiliyor
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "16"
    r.image_settings.exr_codec = "DWAA"
    world(0.0)
    return sc


def world(strength, color=(0.5, 0.6, 0.8)):
    sc = bpy.context.scene
    if sc.world is None:
        sc.world = bpy.data.worlds.new("w")
    if sc.world.node_tree is None:
        sc.world.use_nodes = True
    nt = sc.world.node_tree
    bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None)
    if bg is None:
        bg = nt.nodes.new("ShaderNodeBackground")
        o = nt.nodes.new("ShaderNodeOutputWorld")
        nt.links.new(bg.outputs[0], o.inputs[0])
    bg.inputs[0].default_value = (*color, 1)
    bg.inputs[1].default_value = strength


def aim(ob, target, roll=0.0):
    d = Vector(target) - ob.location
    q = d.to_track_quat("-Z", "Y")
    ob.rotation_euler = q.to_euler()
    if roll:
        ob.rotation_euler.rotate_axis("Z", math.radians(roll))


def area(name, loc, target, size, power, color=(1, 1, 1), sy=None, camera=False, spread=180, roll=0):
    l = bpy.data.lights.new(name, "AREA")
    l.shape = "RECTANGLE" if sy else "SQUARE"
    l.size = size
    if sy:
        l.size_y = sy
    l.energy, l.color = power, color[:3]
    l.spread = math.radians(spread)
    ob = bpy.data.objects.new(name, l)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    aim(ob, target, roll)
    ob.visible_camera = camera
    return ob


def camera(lens=50, loc=(0, -5, 2), target=(0, 0, 0), fstop=None, focus=None):
    c = bpy.data.cameras.new("cam")
    c.lens, c.sensor_width = lens, 36
    c.clip_start, c.clip_end = 0.01, 200
    ob = bpy.data.objects.new("cam", c)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.scene.camera = ob
    ob.location = loc
    aim(ob, target)
    if fstop:
        dof(ob, fstop, focus if focus is not None else target)
    return ob


def dof(cam, fstop, point):
    d = cam.data.dof
    d.use_dof = True
    d.aperture_fstop = fstop
    fwd = cam.matrix_basis.to_3x3() @ Vector((0, 0, -1))
    d.focus_distance = max(0.02, (Vector(point) - cam.location).dot(fwd))
    d.aperture_blades = 0


def render(path):
    sc = bpy.context.scene
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


# --- zamanlama egrileri
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def smooth(x):
    x = clamp(x)
    return x * x * x * (x * (x * 6 - 15) + 10)


def out_expo(x):
    x = clamp(x)
    return 1.0 if x >= 1 else 1 - 2 ** (-10 * x)


def out_cubic(x):
    return 1 - (1 - clamp(x)) ** 3


def in_cubic(x):
    return clamp(x) ** 3


def io_cubic(x):
    x = clamp(x)
    return 4 * x ** 3 if x < .5 else 1 - (-2 * x + 2) ** 3 / 2


def out_back(x, s=1.2):
    x = clamp(x) - 1
    return 1 + (s + 1) * x ** 3 + s * x * x


def lerp(a, b, t):
    if isinstance(a, (tuple, list, Vector)):
        return tuple(p + (q - p) * t for p, q in zip(a, b))
    return a + (b - a) * t


def seg(t, a, b):
    """t'yi [a,b] araliginda 0..1'e tasir"""
    return clamp((t - a) / (b - a)) if b != a else float(t >= a)
