"""Legion 5 15IRX10 - prosedurel 3D model (Blender / bpy).

1 birim = 100 mm. Klavye tablasi z = 0, menteseye dogru +Y, saga dogru +X.
"""
import math
import os
import random

import bpy
from mathutils import Matrix, Vector

MM = 0.01
W, D = 344.9, 255.35            # govde (mm)
X0, X1 = -W / 2, W / 2
Y0, Y1 = -D / 2, D / 2
HINGE_Y, HINGE_Z = 97.0, 3.1    # mentese ekseni (mm)
LID_D = HINGE_Y - Y0            # kapak derinligi
SCR_W, SCR_H = 325.2, 203.3     # 15.1" 16:10 aktif alan
FLOOR_Z = -14.6 * MM

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(HERE, "fonts")
F_BLACK = os.path.join(FONTS, "ArchivoExpanded-Black.ttf")
F_BOLD = os.path.join(FONTS, "ArchivoExpanded-Bold.ttf")
F_MED = os.path.join(FONTS, "ArchivoExpanded-Medium.ttf")


# --------------------------------------------------------------- yardimcilar
def hexc(h, a=1.0):
    """sRGB hex -> dogrusal RGBA"""
    h = h.lstrip("#")
    v = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    v = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in v]
    return (*v, a)


def link(ob, parent=None):
    bpy.context.scene.collection.objects.link(ob)
    if parent:
        ob.parent = parent
    return ob


def empty(name, loc=(0, 0, 0), parent=None):
    e = bpy.data.objects.new(name, None)
    e.location = [c * MM for c in loc]
    return link(e, parent)


def mesh_obj(name, verts, faces, mat=None, parent=None, sharp=35, weighted=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(x * MM, y * MM, z * MM) for x, y, z in verts], [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    link(ob, parent)
    if mat:
        me.materials.append(mat)
    finish(ob, sharp, weighted)
    return ob


def finish(ob, sharp=35, weighted=True):
    me = ob.data
    if sharp is None:
        me.shade_flat()
        return
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(sharp))
    if weighted:
        m = ob.modifiers.new("wn", "WEIGHTED_NORMAL")
        m.keep_sharp = True
        m.weight = 100


def ring(x0, x1, y0, y1, r, z, seg=8, bulge=0.0, nb=0):
    """Yuvarlatilmis dikdortgen halka; r tek sayi ya da (on-sag, arka-sag, arka-sol, on-sol)"""
    rr = (r,) * 4 if not isinstance(r, (tuple, list)) else r
    rr = [max(q, 1e-3) for q in rr]
    pts = []
    corners = ((x1, y0, -1, 1, -90, rr[0]), (x1, y1, -1, -1, 0, rr[1]),
               (x0, y1, 1, -1, 90, rr[2]), (x0, y0, 1, 1, 180, rr[3]))
    for cx, cy, sx, sy, a0, q in corners:
        for i in range(seg + 1):
            a = math.radians(a0 + 90 * i / seg)
            pts.append((cx + sx * q + q * math.cos(a), cy + sy * q + q * math.sin(a), z))
    for i in range(nb):
        t = (i + 1) / (nb + 1)
        xa, xb = x0 + rr[3], x1 - rr[0]
        pts.append((xa + (xb - xa) * t, y0 - bulge * 4 * t * (1 - t), z))
    return pts


def loft_data(rings, cap0=True, cap1=True, off=0):
    n = len(rings[0])
    v = [p for r in rings for p in r]
    f = []
    for k in range(len(rings) - 1):
        for i in range(n):
            j = (i + 1) % n
            f.append((off + k * n + i, off + k * n + j, off + (k + 1) * n + j, off + (k + 1) * n + i))
    if cap0:
        f.append(tuple(off + i for i in reversed(range(n))))
    if cap1:
        f.append(tuple(off + (len(rings) - 1) * n + i for i in range(n)))
    return v, f


def loft(name, rings, mat=None, parent=None, cap0=True, cap1=True, **kw):
    v, f = loft_data(rings, cap0, cap1)
    return mesh_obj(name, v, f, mat, parent, **kw)


def rbox(x0, x1, y0, y1, z0, z1, r=1.0, b=0.3, seg=5):
    """Kenari kirik yuvarlatilmis kutu halkalari"""
    b = min(b, (z1 - z0) / 2.01)
    rg = lambda i, z: ring(x0 + i, x1 - i, y0 + i, y1 - i, max(r - i, 0.05), z, seg)
    return [rg(b, z0), rg(0, z0 + b), rg(0, z1 - b), rg(b * 0.35, z1 - b * 0.35), rg(b, z1)]


class Batch:
    """Cok sayida kucuk parcayi tek mesh'te toplar"""

    def __init__(self):
        self.v, self.f = [], []

    def loft(self, rings, cap0=True, cap1=True):
        v, f = loft_data(rings, cap0, cap1, len(self.v))
        self.v += v
        self.f += f

    def box(self, x0, x1, y0, y1, z0, z1, shear=0.0):
        o = len(self.v)
        s = shear * (z1 - z0)
        self.v += [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                   (x0 + s, y0, z1), (x1 + s, y0, z1), (x1 + s, y1, z1), (x0 + s, y1, z1)]
        self.f += [tuple(o + i for i in q) for q in
                   ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))]

    def make(self, name, mat, parent=None, **kw):
        return mesh_obj(name, self.v, self.f, mat, parent, **kw)


def bool_cut(ob, rings_list):
    """ob'den verilen halkalardan olusan kapali govdeleri cikarir ve mesh'i kalici yapar"""
    cutters = []
    for i, rg in enumerate(rings_list):
        c = loft(f"_cut{i}", rg, None, ob.parent, sharp=None)
        c.location, c.rotation_euler = ob.location, ob.rotation_euler
        cutters.append(c)
    ob.modifiers.clear()
    for c in cutters:
        m = ob.modifiers.new("b", "BOOLEAN")
        m.operation, m.object, m.solver = "DIFFERENCE", c, "EXACT"
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), depsgraph=dg)
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    bpy.data.meshes.remove(old)
    for c in cutters:
        cm = c.data
        bpy.data.objects.remove(c)
        bpy.data.meshes.remove(cm)
    finish(ob, 30)
    return ob


_fonts = {}


def font(path):
    if path not in _fonts:
        _fonts[path] = bpy.data.fonts.load(path)
    return _fonts[path]


def text_mesh_data(s, size, path, extrude=0.0, bevel=0.0, spacing=1.0, align="CENTER", res=3):
    """Metni mm biriminde (verts, faces) olarak dondurur"""
    cu = bpy.data.curves.new("_t", "FONT")
    cu.body, cu.font, cu.size = s, font(path), size
    cu.align_x, cu.align_y = align, "CENTER"
    cu.extrude, cu.bevel_depth, cu.bevel_resolution = extrude, bevel, 2
    cu.space_character, cu.resolution_u = spacing, res
    ob = bpy.data.objects.new("_t", cu)
    bpy.context.scene.collection.objects.link(ob)
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), depsgraph=dg)
    v = [tuple(p.co) for p in me.vertices]
    f = [tuple(p.vertices) for p in me.polygons]
    bpy.data.meshes.remove(me)
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    return v, f


def text_obj(name, s, size, path, mat, parent=None, **kw):
    v, f = text_mesh_data(s, size, path, **kw)
    return mesh_obj(name, v, f, mat, parent, sharp=30, weighted=False)


# --------------------------------------------------------------- malzemeler
def nodes_of(mat):
    if mat.node_tree is None:
        mat.use_nodes = True
    return mat.node_tree


def principled(name, color, metallic=0.0, rough=0.4, noise=None, **kw):
    m = bpy.data.materials.new(name)
    nt = nodes_of(m)
    b = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if b is None:
        nt.nodes.clear()
        b = nt.nodes.new("ShaderNodeBsdfPrincipled")
        o = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(b.outputs[0], o.inputs[0])
    b.inputs["Base Color"].default_value = color
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    for k, v in kw.items():
        b.inputs[k.replace("_", " ")].default_value = v
    if noise:
        scale, amount = noise
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = 1.0
        r = nt.nodes.new("ShaderNodeMapRange")
        r.inputs["To Min"].default_value = rough - amount
        r.inputs["To Max"].default_value = rough + amount
        nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
        nt.links.new(n.outputs[0], r.inputs["Value"])
        nt.links.new(r.outputs[0], b.inputs["Roughness"])
    return m


def emission(name, color, strength, sampled=False):
    m = bpy.data.materials.new(name)
    nt = nodes_of(m)
    nt.nodes.clear()
    e = nt.nodes.new("ShaderNodeEmission")
    e.name = "E"
    e.inputs[0].default_value = color
    e.inputs[1].default_value = strength
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(e.outputs[0], o.inputs[0])
    m.cycles.emission_sampling = "AUTO" if sampled else "NONE"
    return m


RGB_STOPS = ((0.0, "#00B7FF"), (0.30, "#2440FF"), (0.55, "#9A1CFF"), (0.78, "#FF1F7A"), (1.0, "#FF7A14"))


def rgb_group(root):
    """Klavye isigi: konuma gore akan renk + merkezden yayilan ates dalgasi"""
    g = bpy.data.node_groups.new("RGB", "ShaderNodeTree")
    g.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    g.interface.new_socket("Strength", in_out="OUTPUT", socket_type="NodeSocketFloat")
    N, L = g.nodes, g.links

    def val(name, v):
        n = N.new("ShaderNodeValue")
        n.name = name
        n.outputs[0].default_value = v
        return n.outputs[0]

    def mth(op, a, b=None, c=None, clamp=False):
        n = N.new("ShaderNodeMath")
        n.operation, n.use_clamp = op, clamp
        for i, q in enumerate((a, b, c)):
            if q is None:
                continue
            if isinstance(q, (int, float)):
                n.inputs[i].default_value = q
            else:
                L.new(q, n.inputs[i])
        return n.outputs[0]

    tc = N.new("ShaderNodeTexCoord")
    tc.object = root
    sp = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Object"], sp.inputs[0])
    x, y = sp.outputs[0], sp.outputs[1]
    phase, freq, slant = val("phase", 0.0), val("freq", 0.17), val("slant", 0.35)
    p = mth("SUBTRACT", mth("MULTIPLY", mth("ADD", x, mth("MULTIPLY", y, slant)), freq), phase)
    p = mth("FRACT", p)
    tri = mth("SUBTRACT", 1.0, mth("ABSOLUTE", mth("SUBTRACT", mth("MULTIPLY", p, 2.0), 1.0)))
    cr = N.new("ShaderNodeValToRGB")
    el = cr.color_ramp.elements
    while len(el) > 1:
        el.remove(el[-1])
    el[0].position, el[0].color = RGB_STOPS[0][0], hexc(RGB_STOPS[0][1])
    for pos, c in RGB_STOPS[1:]:
        e = el.new(pos)
        e.color = hexc(c)
    L.new(tri, cr.inputs[0])
    # atesleme dalgasi
    dx, dy = mth("SUBTRACT", x, val("cx", -0.3)), mth("SUBTRACT", y, val("cy", 0.35))
    d = mth("SQRT", mth("ADD", mth("MULTIPLY", dx, dx), mth("MULTIPLY", dy, dy)))
    rad = val("radius", 9.0)
    inside = mth("DIVIDE", mth("SUBTRACT", rad, d), 0.35, clamp=True)
    edge = mth("DIVIDE", mth("SUBTRACT", d, mth("SUBTRACT", rad, 0.18)), 0.22)
    wave = mth("EXPONENT", mth("MULTIPLY", mth("MULTIPLY", edge, edge), -1.0))
    s = mth("ADD", inside, mth("MULTIPLY", wave, val("front", 0.0)))
    s = mth("MULTIPLY", s, val("strength", 1.0))
    out = N.new("NodeGroupOutput")
    L.new(cr.outputs[0], out.inputs[0])
    L.new(s, out.inputs[1])
    return g


def rgb_material(name, group, gain):
    m = bpy.data.materials.new(name)
    nt = nodes_of(m)
    nt.nodes.clear()
    g = nt.nodes.new("ShaderNodeGroup")
    g.node_tree = group
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = gain
    e = nt.nodes.new("ShaderNodeEmission")
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(g.outputs[0], e.inputs[0])
    nt.links.new(g.outputs[1], mul.inputs[0])
    nt.links.new(mul.outputs[0], e.inputs[1])
    nt.links.new(e.outputs[0], o.inputs[0])
    m.cycles.emission_sampling = "NONE"
    return m


def screen_material(img):
    """OLED: goruntu isimasi + parlak cam yansimasi"""
    m = bpy.data.materials.new("screen")
    nt = nodes_of(m)
    b = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    b.inputs["Base Color"].default_value = (0.002, 0.002, 0.002, 1)
    b.inputs["Roughness"].default_value = 0.10
    b.inputs["Specular IOR Level"].default_value = 0.16
    t = nt.nodes.new("ShaderNodeTexImage")
    t.name = "IMG"
    t.image, t.interpolation, t.extension = img, "Cubic", "EXTEND"
    nt.links.new(t.outputs[0], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = 1.0
    b.name = "BSDF"
    m.cycles.emission_sampling = "FRONT"
    return m


def make_materials(root):
    M = {}
    M["metal"] = principled("metal", (0.085, 0.09, 0.105, 1), 1.0, 0.36, noise=(260, 0.05))
    M["lid"] = principled("lid", (0.080, 0.085, 0.10, 1), 1.0, 0.33, noise=(300, 0.05))
    M["deck"] = principled("deck", (0.060, 0.064, 0.075, 1), 1.0, 0.42, noise=(280, 0.05))
    M["tray"] = principled("tray", (0.034, 0.036, 0.042, 1), 0.7, 0.50)
    M["black"] = principled("black", (0.010, 0.010, 0.012, 1), 0.0, 0.38)
    M["bezel"] = principled("bezel", (0.006, 0.006, 0.007, 1), 0.0, 0.30)
    M["key"] = principled("key", (0.013, 0.013, 0.015, 1), 0.0, 0.46)
    M["rubber"] = principled("rubber", (0.006, 0.006, 0.006, 1), 0.0, 0.8)
    M["pad"] = principled("pad", (0.045, 0.048, 0.056, 1), 0.85, 0.36)
    M["chrome"] = principled("chrome", (0.42, 0.44, 0.50, 1), 1.0, 0.13)
    M["logo"] = principled("logo", (0.30, 0.32, 0.37, 1), 1.0, 0.10)
    M["steel"] = principled("steel", (0.45, 0.46, 0.48, 1), 1.0, 0.28)
    M["copper"] = principled("copper", (0.86, 0.40, 0.21, 1), 1.0, 0.24)
    M["gold"] = principled("gold", (0.95, 0.66, 0.28, 1), 1.0, 0.24)
    M["lens"] = principled("lens", (0.012, 0.010, 0.030, 1), 0.0, 0.05, Specular_IOR_Level=1.0)
    M["dark"] = principled("dark", (0.004, 0.004, 0.005, 1), 0.0, 0.7)
    g = rgb_group(root)
    M["rgb"] = g
    M["legend"] = rgb_material("legend", g, 7.0)
    M["glow"] = rgb_material("glow", g, 1.15)
    M["power"] = emission("power", hexc("#DDF3FF"), 0.0)
    return M


# --------------------------------------------------------------- klavye (Turkce Q)
U, UN = 17.4, 15.3
KX, KNX = -162.0, 101.0
ROW = {"F": (78.3, 11.4), 1: (63.6, 18.0), 2: (45.6, 18.0), 3: (27.6, 18.0), 4: (9.6, 18.0), 5: (-8.4, 18.0)}
ARROW_DY = -2.6


def keyboard_layout():
    K = []

    def row(r, items, x0=KX, u=U):
        x, (yc, h) = x0, ROW[r]
        for lab, w in items:
            if lab is not None:
                K.append(dict(id=lab, x=x + w * u / 2, y=yc, w=w * u, h=h, r=r))
            x += w * u

    row("F", [(k, 1) for k in ("Esc", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12", "Ins", "Del")])
    row(1, [('"', 1)] + [(c, 1) for c in "1234567890*-"] + [("Back", 2)])
    row(2, [("Tab", 1.5)] + [(c, 1) for c in "QWERTYUIOPĞÜ"] + [("Enter", 1.5)])
    row(3, [("Caps", 1.75)] + [(c, 1) for c in "ASDFGHJKLŞİ,"] + [("Enter2", 1.25)])
    row(4, [("Shift", 1.25), ("<", 1)] + [(c, 1) for c in "ZXCVBNMÖÇ."] + [("ShiftR", 2.75)])
    row(5, [("Ctrl", 1.25), ("Fn", 1), ("Win", 1), ("Alt", 1.25), ("Space", 5.25), ("AltGr", 1.125), ("CtrlR", 1.125)])
    ax = KX + 12 * U
    y5 = ROW[5][0] + ARROW_DY
    K.append(dict(id="up", x=ax + 1.5 * U, y=y5, w=U, h=18.0, r=6))
    for i, k in enumerate(("left", "down", "right")):
        K.append(dict(id=k, x=ax + (i + 0.5) * U, y=y5 - 18.0, w=U, h=18.0, r=6))
    row("F", [("Home", 1), ("End", 1), ("PgUp", 1), ("PgDn", 1)], KNX, UN)
    row(1, [("Num", 1), ("n/", 1), ("n*", 1), ("n-", 1)], KNX, UN)
    row(2, [("n7", 1), ("n8", 1), ("n9", 1)], KNX, UN)
    row(3, [("n4", 1), ("n5", 1), ("n6", 1)], KNX, UN)
    row(4, [("n1", 1), ("n2", 1), ("n3", 1)], KNX, UN)
    row(5, [("n0", 2), ("n,", 1)], KNX, UN)
    xc = KNX + 3.5 * UN
    K.append(dict(id="n+", x=xc, y=(ROW[2][0] + ROW[3][0]) / 2, w=UN, h=36.0, r=2))
    K.append(dict(id="nEnter", x=xc, y=(ROW[4][0] + ROW[5][0]) / 2, w=UN, h=36.0, r=4))
    return K


SMALL = {"Esc", "Ins", "Del", "Back", "Tab", "Enter", "Caps", "Shift", "ShiftR", "Ctrl", "CtrlR", "Fn", "Alt", "AltGr",
         "Home", "End", "PgUp", "PgDn", "Num", "nEnter"} | {f"F{i}" for i in range(1, 13)}
LABEL = {"ShiftR": "Shift", "CtrlR": "Ctrl", "nEnter": "Enter", "Num": "NumLk"}


def key_rings(k, gap=2.5, dz=0.0):
    x0, x1 = k["x"] - k["w"] / 2 + gap / 2, k["x"] + k["w"] / 2 - gap / 2
    y0, y1 = k["y"] - k["h"] / 2 + gap / 2, k["y"] + k["h"] / 2 - gap / 2
    if k["id"] == "Enter":
        y0 -= 2.5
    fn = k["h"] < 14
    rb, rt = (1.6, 1.2) if fn else (3.4, 1.7)
    bu = 0.25 if fn else 0.65
    out = []
    for ins, z in ((0.0, -1.7), (0.10, 0.18), (0.30, 0.46), (0.75, 0.60), (2.4, 0.50)):
        r = (max(rb - ins, .3), max(rt - ins, .3), max(rt - ins, .3), max(rb - ins, .3))
        out.append(ring(x0 + ins, x1 - ins, y0 + ins, y1 - ins, r, z + dz, 5, bu, 6))
    return out


def build_keyboard(root, M, separate=()):
    K = keyboard_layout()
    caps, leg = Batch(), Batch()
    keys = {}
    glyph = {}

    def put(batch, s, size, x, y, z, spacing=1.0, path=F_MED):
        if (s, size) not in glyph:
            glyph[(s, size)] = text_mesh_data(s, size, path, spacing=spacing, res=4)
        v, f = glyph[(s, size)]
        o = len(batch.v)
        batch.v += [(a + x, b + y, z) for a, b, _ in v]
        batch.f += [tuple(i + o for i in q) for q in f]

    def tri(batch, x, y, z, s, rot):
        o = len(batch.v)
        for a in (90, 210, 330):
            t = math.radians(a + rot)
            batch.v.append((x + s * math.cos(t), y + s * math.sin(t), z))
        batch.f.append((o, o + 1, o + 2))

    def legends(batch, k, ox=0.0, oy=0.0):
        i, z = k["id"], 0.56
        x, y = k["x"] - ox, k["y"] - oy
        if i in ("Space", "Enter2"):
            return
        if i in ("up", "down", "left", "right"):
            tri(batch, x, y, z, 2.3, {"up": 0, "down": 180, "left": 90, "right": -90}[i])
            return
        if i == "Win":
            for a in (-1, 1):
                for b in (-1, 1):
                    o = len(batch.v)
                    cx, cy, h = x + a * 1.25, y + b * 1.25, 1.0
                    batch.v += [(cx - h, cy - h, z), (cx + h, cy - h, z), (cx + h, cy + h, z), (cx - h, cy + h, z)]
                    batch.f.append((o, o + 1, o + 2, o + 3))
            return
        s = LABEL.get(i, i[1:] if len(i) == 2 and i[0] == "n" else i)
        if i in SMALL:
            put(batch, s, 2.9 if k["h"] > 14 else 2.7, x, y, z)
        else:
            put(batch, s, 6.4, x, y, z)

    for k in K:
        if k["id"] in separate:
            pv = empty("key_" + k["id"], (k["x"], k["y"], 0), root)
            b, l = Batch(), Batch()
            kk = dict(k, x=0, y=0)
            b.loft(key_rings(kk), cap0=False)
            b.make("cap_" + k["id"], M["key"], pv, sharp=40)
            legends(l, kk)
            l.make("leg_" + k["id"], M["legend"], pv, sharp=None)
            keys[k["id"]] = pv
        else:
            caps.loft(key_rings(k, dz=-0.012 if k["id"] == "Enter2" else 0.0), cap0=False)
            legends(leg, k)
    caps.make("keycaps", M["key"], root, sharp=40)
    leg.make("legends", M["legend"], root, sharp=None)
    # tuslarin altindaki isik tablasi
    gl = Batch()
    gl.box(-163.6, 163.0, -16.9, 84.4, -2.75, -2.45)
    ax = KX + 12 * U
    gl.box(ax - 0.4, ax + 3 * U + 0.4, ROW[5][0] + ARROW_DY - 27.0, -16.8, -2.75, -2.45)
    gl.make("keyglow", M["glow"], root, sharp=None)
    return keys


def well_cutters():
    """Klavye yuvasi + touchpad yuvasi"""
    top = 84.9
    c = lambda x0, x1, y0, y1, r=2.2, z=-2.5: [ring(x0, x1, y0, y1, r, z, 5), ring(x0, x1, y0, y1, r, -0.35, 5),
                                              ring(x0 - .35, x1 + .35, y0 - .35, y1 + .35, r + .3, 0.0, 5),
                                              ring(x0 - .9, x1 + .9, y0 - .9, y1 + .9, r + .9, 1.0, 5)]
    r4 = ROW[4][0] - 9.0 - 0.5
    r5 = ROW[5][0] - 9.0 - 0.5
    ax = KX + 12 * U
    ay = ROW[5][0] + ARROW_DY
    return [
        c(KX - .9, KNX + 4 * UN + .9, r4, top),
        c(KX - .9, KX + 12 * U + .3, r5, r4 + 6),
        c(KNX - .5, KNX + 4 * UN + .9, r5, r4 + 6),
        c(ax + U - .5, ax + 2 * U + .5, ay - 12, r4 + 6),
        c(ax - .5, ax + 3 * U + .5, ay - 27.6, ay - 8.6),
        c(PAD[0], PAD[1], PAD[2], PAD[3], 3.2, -0.5),
    ]


PAD = (-31.5 - 60, -31.5 + 60, -113.5, -38.5)


# --------------------------------------------------------------- LEGION yazisi
def legion_logo_data(h=13.0, extrude=0.25):
    """LEGION yazisi: genis, koseli harfler; O harfi uc kollu amblem"""
    B = Batch()
    t = h * 0.215          # cizgi kalinligi
    w = h * 1.02
    gap = h * 0.36
    x = 0.0
    z0, z1 = 0.0, extrude

    def poly(pts):
        n = len(pts)
        o = len(B.v)
        B.v += [(a, b, z0) for a, b in pts] + [(a, b, z1) for a, b in pts]
        B.f.append(tuple(o + n + i for i in range(n)))
        for i in range(n):
            j = (i + 1) % n
            B.f.append((o + i, o + j, o + n + j, o + n + i))

    c = h * 0.13  # kose kirigi
    # L
    poly([(x, 0), (x + w * .92, 0), (x + w * .92, t), (x + t, t), (x + t, h), (x, h)])
    x += w * .92 + gap
    # E
    poly([(x, 0), (x + w, 0), (x + w, t), (x + t, t), (x + t, (h - t) / 2), (x + w * .9, (h - t) / 2),
          (x + w * .9, (h + t) / 2), (x + t, (h + t) / 2), (x + t, h - t), (x + w, h - t), (x + w, h), (x, h)])
    x += w + gap
    # G
    poly([(x + c, 0), (x + w * 1.05, 0), (x + w * 1.05, h * .56), (x + w * .5, h * .56), (x + w * .5, h * .56 - t),
          (x + w * 1.05 - t, h * .56 - t), (x + w * 1.05 - t, t), (x + t + c * .4, t), (x + t, t + c * .4),
          (x + t, h - t - c * .4), (x + t + c * .4, h - t), (x + w * 1.05, h - t), (x + w * 1.05, h), (x + c, h),
          (x, h - c), (x, c)])
    x += w * 1.05 + gap
    # I
    poly([(x, 0), (x + t, 0), (x + t, h), (x, h)])
    x += t + gap
    # O: uc parca halka + uc kol
    cx, cy, R, r = x + h * .56, h / 2, h * .56, h * .56 - t * .92
    for k in range(3):
        a0, a1 = 90 + 120 * k + 13, 90 + 120 * (k + 1) - 13
        n = 14
        outer = [(cx + R * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + R * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]
        inner = [(cx + r * math.cos(math.radians(a1 - 3 - (a1 - a0 - 6) * i / n)), cy + r * math.sin(math.radians(a1 - 3 - (a1 - a0 - 6) * i / n))) for i in range(n + 1)]
        poly(outer + inner)
        a = math.radians(90 + 120 * k)
        d, nrm = Vector((math.cos(a), math.sin(a))), Vector((-math.sin(a), math.cos(a)))
        q = [d * (R * .16) + nrm * t * .30, d * (R * .16) - nrm * t * .30, d * (R * .98) - nrm * t * .46, d * (R * .98) + nrm * t * .46]
        poly([(cx + p.x, cy + p.y) for p in q])
    x += h * 1.12 + gap
    # N
    poly([(x, 0), (x + t, 0), (x + t, h - t * 1.75), (x + w * 1.05 - t * 1.25, 0), (x + w * 1.05, 0), (x + w * 1.05, h),
          (x + w * 1.05 - t, h), (x + w * 1.05 - t, t * 1.75), (x + t * 1.25, h), (x, h)])
    x += w * 1.05
    B.v = [(a - x / 2, b - h / 2, z) for a, b, z in B.v]
    return B


def power_button(root, M):
    """Klavyenin ustundeki amblem seklinde guc tusu"""
    y = 91.0
    B, G = Batch(), Batch()
    R = 4.3
    B.loft([ring(-R, R, y - R, y + R, R, z, 8) for z in (0.0, 0.10)] + [ring(-R + .3, R - .3, y - R + .3, y + R - .3, R - .3, 0.22, 8)])
    B.make("pwr_btn", M["black"], root, sharp=30)
    n = 12
    for k in range(3):
        a0, a1 = 90 + 120 * k + 14, 90 + 120 * (k + 1) - 14
        o = len(G.v)
        for i in range(n + 1):
            a = math.radians(a0 + (a1 - a0) * i / n)
            G.v += [(R * .82 * math.cos(a), y + R * .82 * math.sin(a), 0.26), (R * .62 * math.cos(a), y + R * .62 * math.sin(a), 0.26)]
        G.f += [(o + 2 * i, o + 2 * i + 2, o + 2 * i + 3, o + 2 * i + 1) for i in range(n)]
        a = math.radians(90 + 120 * k)
        d, nm = Vector((math.cos(a), math.sin(a))), Vector((-math.sin(a), math.cos(a)))
        o = len(G.v)
        for p in (d * R * .12 + nm * .3, d * R * .12 - nm * .3, d * R * .8 - nm * .45, d * R * .8 + nm * .45):
            G.v.append((p.x, y + p.y, 0.26))
        G.f.append((o, o + 1, o + 2, o + 3))
    G.make("pwr_led", M["power"], root, sharp=None)


# --------------------------------------------------------------- laptop
class Laptop:
    pass


def build_laptop(screen_img, separate_keys=(), detail=True):
    L = Laptop()
    root = empty("laptop")
    L.root = root
    M = make_materials(root)
    L.M = M
    L.deck_grp = empty("deck_grp", parent=root)
    L.tray_grp = empty("tray_grp", parent=root)

    # --- alt tabla (icinden gorulebilen sig tepsi)
    rg = lambda i, z, r=7.5, yb=Y1: ring(X0 + i, X1 - i, Y0 + i, yb - i, (max(r - i, .5),) * 4, z, 8)
    tray = loft("tray", [rg(15, -13.0), rg(13.6, -12.8), rg(1.2, -9.0), rg(0.25, -8.75), rg(0.2, -8.65), rg(1.8, -8.65), rg(4.5, -11.6)],
                M["tray"], L.tray_grp)
    feet = Batch()
    feet.loft(rbox(-140, 140, 92, 101, -14.6, -12.7, 3.5, .5))
    for sx in (-1, 1):
        a, b = sorted((sx * 90, sx * 140))
        feet.loft(rbox(a, b, -112, -105, -14.6, -12.7, 3, .5))
    feet.make("feet", M["rubber"], L.tray_grp)

    # --- ust kasa
    YB = HINGE_Y + 3.6
    rd = lambda i, z: ring(X0 + i, X1 - i, Y0 + i, YB + .4 - i * .02, (max(7.5 - i, .5), .3, .3, max(7.5 - i, .5)), z, 8)
    deck = loft("deck", [rd(0.2, -8.6), rd(0, -8.3), rd(0, -0.85), rd(0.12, -0.45), rd(0.42, -0.14), rd(0.85, 0.0)], M["deck"], L.deck_grp)
    cuts = well_cutters()
    # yan havalandirma + portlar
    side = lambda sx, ya, yb, za, zb, dep=9.0, r=.8: [
        [(p[2], p[0], p[1]) for p in ring(ya, yb, za, zb, r, sx * q, 4)] for q in ((172.45 - dep, 174) if sx > 0 else (174, 172.45 - dep))]
    ports_l = [("rj", 30.5, 46.5, -8.0, -1.4), ("c1", 14.5, 23.5, -6.1, -2.9), ("c2", 0.5, 9.5, -6.1, -2.9), ("a1", -20.5, -7.0, -7.4, -1.7)]
    ports_r = [("a2", 24.0, 37.5, -7.4, -1.7), ("a3", 4.0, 17.5, -7.4, -1.7), ("jack", -9.0, -5.3, -6.35, -2.65), ("sw", -25.5, -17.5, -5.9, -3.2)]
    for sx, pl in ((-1, ports_l), (1, ports_r)):
        cuts.append(side(sx, 55, 92, -7.6, -1.6))
        for n, a, b, c, d in pl:
            r = {"c": 1.55, "j": 1.8, "s": 1.3}.get(n[0], .45)
            cuts.append(side(sx, a, b, c, d, 1.0 if n == "sw" else 8.0, r))
    bool_cut(deck, cuts)
    L.deck = deck
    inn, bars, met = Batch(), Batch(), Batch()
    for sx, pl in ((-1, ports_l), (1, ports_r)):
        xo = sx * 172.2
        for i in range(8):
            y = 57.6 + i * 4.55
            a, b = sorted((xo, xo - sx * 1.6))
            bars.box(a, b, y, y + 1.5, -7.7, -1.5)
        for i in range(24):
            y = 55.5 + i * 1.5
            a, b = sorted((xo - sx * 4.0, xo - sx * 8.0))
            met.box(a, b, y, y + .35, -7.6, -1.6)
        for n, a, b, c, d in pl:
            p, q = sorted((xo - sx * .8, xo - sx * 7.5))
            if n[0] == "a":
                inn.box(p, q, a + 1.1, b - 1.1, (c + d) / 2 + .35, (c + d) / 2 + 2.0)
            elif n[0] == "c":
                met.box(p, q, a + 1.6, b - 1.6, (c + d) / 2 - .35, (c + d) / 2 + .35)
            elif n == "sw":
                p, q = sorted((xo - sx * .1, xo - sx * .9))
                bars.box(p, q, a + 3.8, a + 6.6, c + .5, d - .5)
    inn.make("port_in", M["black"], L.deck_grp, sharp=None)
    bars.make("side_bars", M["metal"], L.deck_grp, sharp=None)
    met.make("side_fins", M["steel"], L.deck_grp, sharp=None)

    # --- touchpad
    x0, x1, y0, y1 = PAD
    loft("pad", [ring(x0 + .25, x1 - .25, y0 + .25, y1 - .25, 3.0, -.5, 6), ring(x0 + .25, x1 - .25, y0 + .25, y1 - .25, 3.0, -.22, 6),
                 ring(x0 + .45, x1 - .45, y0 + .45, y1 - .45, 2.8, -.12, 6)], M["pad"], L.deck_grp)

    # --- arka isi blogu
    b0, b1 = YB, Y1
    rb = lambda i, z, j=0.0: ring(X0 + i, X1 - i, b0 + j, b1 - i, (.6, max(8.5 - i, 1), max(8.5 - i, 1), .6), z, 8)
    rear = loft("rear", [rb(1.6, -9.2), rb(.2, -8.6), rb(0, -8.3), rb(0, 3.4), rb(.18, 3.95), rb(.6, 4.35, .3), rb(1.3, 4.5, .9)], M["metal"], L.deck_grp)
    groups = ((-161, -62), (-48, 48), (62, 161))
    rz0, rz1 = -7.4, 2.4
    bool_cut(rear, [[[(p[0], q, p[1]) for p in ring(a, b, rz0, rz1, 1.6, 0, 5)][::-1] for q in (108.0, 130.0)] for a, b in groups])
    lou, fin = Batch(), Batch()
    for a, b in groups:
        n = int((b - a) / 5.2)
        for i in range(n + 1):
            x = a + (b - a) * i / n
            lou.box(x - 2.2, x - .6, 125.3, 127.35, rz0 - .3, rz1 + .3, shear=.32)
        m = int((b - a) / 1.7)
        for i in range(m):
            x = a + .4 + i * 1.7
            fin.box(x, x + .35, 110, 121.5, rz0 - .2, rz1 + .2)
    lou.make("louvers", M["metal"], L.deck_grp, sharp=None)
    L.fins = fin.make("fins", M["copper"], L.deck_grp, sharp=None)

    power_button(L.deck_grp, M)
    L.keys = build_keyboard(L.deck_grp, M, separate_keys)

    # --- mentese + kapak
    hinge = Batch()
    for sx in (-1, 1):
        c = sx * 98
        n = 20
        rngs = [[(q, HINGE_Y + 2.5 * math.cos(2 * math.pi * i / n), HINGE_Z + 2.5 * math.sin(2 * math.pi * i / n)) for i in range(n)] for q in (c - 30, c + 30)]
        hinge.loft(rngs)
    hinge.make("hinge", M["black"], L.deck_grp, sharp=40)

    lid = empty("lid", (0, HINGE_Y, HINGE_Z), L.deck_grp)
    L.lid = lid
    T0, T1 = -2.4, 3.1
    rl = lambda i, z, k=0.0: ring(X0 + .35 + i, X1 - .35 - i, -LID_D + i, 0 - i - k, (max(7.2 - i, .4), 2.2, 2.2, max(7.2 - i, .4)), z, 8)
    loft("lid_shell", [rl(1.0, T0), rl(.25, T0 + .25), rl(0, T0 + .8), rl(0, 1.7), rl(.10, 2.3), rl(.38, 2.75), rl(.85, 3.0), rl(1.5, T1)],
         M["lid"], lid)
    # kamera cikintisi
    bump = Batch()
    pr = lambda i, z: [(sx * (w - i), -LID_D + yy + i * .5, z) for sx, w, yy in ((1, 36, 1.0), (1, 30, -3.1), (-1, 30, -3.1), (-1, 36, 1.0))][::-1]
    bump.loft([pr(.5, T0), pr(0, T0 + .4), pr(0, 1.6), pr(.8, 2.4)])
    bump.make("cam_bump", M["lid"], lid, sharp=40)
    # cerceve
    sx0, sx1 = -SCR_W / 2, SCR_W / 2
    sy1 = -14.2                      # ekran alt kenari (menteseye yakin)
    sy0 = sy1 - SCR_H
    fr = [rl(1.3, T0 + .1), rl(1.5, T0 - .25), rl(2.0, T0 - .4)]
    fr.append(ring(sx0 - .1, sx1 + .1, sy0 - .1, sy1 + .1, 1.0, T0 - .4, 8))
    fr.append(ring(sx0, sx1, sy0, sy1, .9, T0 - .05, 8))
    v, f = loft_data([r[::-1] for r in fr], False, False)
    mesh_obj("bezel", v, f, M["bezel"], lid)
    cam = Batch()
    cy = -LID_D + 3.3
    cam.loft([ring(-q, q, cy - q, cy + q, q, z, 10)[::-1] for q, z in ((2.0, T0 - .38), (2.0, T0 - .50), (1.7, T0 - .52), (1.55, T0 - .44))], cap1=False)
    cam.make("camera", M["chrome"], lid, sharp=30)
    ln = Batch()
    ln.loft([ring(-q, q, cy - q, cy + q, max(q, .02), z, 10)[::-1] for q, z in ((1.6, T0 - .43), (1.15, T0 - .47), (.75, T0 - .44), (.45, T0 - .52), (.2, T0 - .55))])
    ln.make("lens", M["lens"], lid, sharp=60)
    # panel
    me = bpy.data.meshes.new("panel")
    zq = T0 - .06
    me.from_pydata([(sx0 * MM, sy1 * MM, zq * MM), (sx0 * MM, sy0 * MM, zq * MM), (sx1 * MM, sy0 * MM, zq * MM), (sx1 * MM, sy1 * MM, zq * MM)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(name="UV")
    for i, c in enumerate(((0, 0), (0, 1), (1, 1), (1, 0))):
        uv.data[i].uv = c
    M["screen"] = screen_material(screen_img)
    me.materials.append(M["screen"])
    L.panel = link(bpy.data.objects.new("panel", me), lid)
    # panel yonunu kontrol et: normal -Z olmali (kullaniciya bakan)
    if me.polygons[0].normal.z > 0:
        me.flip_normals()
    # kapak logosu (kapak acikken arkadan dogru okunur)
    B = legion_logo_data(12.5, .22)
    lg = B.make("lid_logo", M["logo"], lid, sharp=None)
    lg.rotation_euler.z = math.pi
    lg.location = (0, -LID_D * .5 * MM, (T1 - .02) * MM)
    L.logo = lg
    set_lid(L, 0)
    return L


def set_lid(L, deg):
    L.lid.rotation_euler.x = -math.radians(deg)


def rgb(L, **kw):
    n = L.M["rgb"].nodes
    for k, v in kw.items():
        n[k].outputs[0].default_value = v


def set_power(L, s):
    L.M["power"].node_tree.nodes["E"].inputs[1].default_value = s


def set_screen(L, strength):
    L.M["screen"].node_tree.nodes["BSDF"].inputs["Emission Strength"].default_value = strength
