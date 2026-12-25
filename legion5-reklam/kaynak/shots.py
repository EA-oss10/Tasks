"""Reklamin 3D cekimleri. Her cekim: kur() -> (guncelle(t), hareketli_nesneler)."""
import math
import os
import random

import bpy
from mathutils import Vector

import internals as I
import model as A
from model import MM, hexc
from studio import (aim, area, camera, clamp, dof, in_cubic, io_cubic, lerp, out_back, out_cubic, out_expo, seg,
                    smooth, world)

SCR = os.environ.get("LEGION_SCR", "/tmp/legion_scr")
FPS = 30
SHOTS = {}


def shot(name, dur, step=1, w=1440, h=810, spp=9, blur=False, seq=None):
    def deco(fn):
        SHOTS[name] = dict(fn=fn, dur=dur, n=round(dur * FPS), step=step, w=w, h=h, spp=spp, blur=blur, seq=seq)
        return fn
    return deco


# --------------------------------------------------------------- ortak
class Screen:
    """Laptop ekranindaki goruntu dizisi"""

    def __init__(self, seq="dongu"):
        self.dir, self.i = os.path.join(SCR, seq), -1
        self.img = bpy.data.images.load(os.path.join(self.dir, "0000.jpg"))

    def set(self, i):
        n = len([f for f in os.listdir(self.dir) if f.endswith(".jpg")])
        i = int(clamp(i, 0, n - 1))
        if i != self.i:
            self.i = i
            self.img.filepath = os.path.join(self.dir, f"{i:04d}.jpg")
            self.img.reload()


def floor(rough=0.20, color=(0.012, 0.013, 0.016, 1), z=A.FLOOR_Z, size=80):
    v = [(-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)]
    me = bpy.data.meshes.new("floor")
    me.from_pydata(v, [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new("floor", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.location.z = z
    me.materials.append(A.principled("floor", color, 0.0, rough))
    return ob


def halo(center, size, color, strength, name="halo", power=2.2):
    """Arkadaki yumusak isik bulutu (gurultusuz; yalnizca kamera ve yansimalarda gorunur)"""
    m = bpy.data.materials.new(name)
    nt = A.nodes_of(m)
    N, L = nt.nodes, nt.links
    N.clear()
    tc = N.new("ShaderNodeTexCoord")
    ln = N.new("ShaderNodeVectorMath")
    ln.operation = "LENGTH"
    L.new(tc.outputs["Object"], ln.inputs[0])
    sub = N.new("ShaderNodeMath")
    sub.operation, sub.use_clamp = "SUBTRACT", True
    sub.inputs[0].default_value = 1.0
    L.new(ln.outputs["Value"], sub.inputs[1])
    pw = N.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = power
    L.new(sub.outputs[0], pw.inputs[0])
    mu = N.new("ShaderNodeMath")
    mu.name, mu.operation = "K", "MULTIPLY"
    mu.inputs[1].default_value = strength
    L.new(pw.outputs[0], mu.inputs[0])
    e = N.new("ShaderNodeEmission")
    e.inputs[0].default_value = hexc(color)
    L.new(mu.outputs[0], e.inputs[1])
    o = N.new("ShaderNodeOutputMaterial")
    tr, ad = N.new("ShaderNodeBsdfTransparent"), N.new("ShaderNodeAddShader")
    L.new(e.outputs[0], ad.inputs[0])
    L.new(tr.outputs[0], ad.inputs[1])
    L.new(ad.outputs[0], o.inputs[0])
    m.cycles.emission_sampling = "NONE"
    me = bpy.data.meshes.new(name)
    me.from_pydata([(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1)], [], [(0, 1, 2, 3)])
    me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.location, ob.scale = center, (size[0], 1, size[1])
    ob.visible_diffuse = False
    ob["k"] = strength
    return ob


def set_halo(ob, k):
    ob.data.materials[0].node_tree.nodes["K"].inputs[1].default_value = k


def cam_move(cam, loc, tgt, roll=0.0, f=None, focus=None):
    cam.location = loc
    aim(cam, tgt, roll)
    if f:
        dof(cam, f, focus if focus is not None else tgt)


def tint(mat, color, rough=None):
    """Bir cekime ozel malzeme ayari"""
    for q in mat.node_tree.nodes:
        if q.type == "BSDF_PRINCIPLED":
            q.inputs["Base Color"].default_value = (*color, 1)
            if rough is not None and not q.inputs["Roughness"].is_linked:
                q.inputs["Roughness"].default_value = rough


def drift(t, a, s):
    """Elde tutulan kamera hissi icin cok kucuk salinim"""
    return Vector((math.sin(t * 1.3 + s) + .5 * math.sin(t * 2.9 + s * 2), math.sin(t * 1.7 + s * 3) * .8, math.sin(t * 1.1 + s * 5) * .7)) * a


def letters(word_h, y, z, gap=None, five=True):
    """Arkada parlayan dev LEGION 5 harfleri (her harf ayri nesne)"""
    h = word_h
    full = A.legion_logo_data(100, 4)
    # harflere ayir: x bosluklarindan
    islands, cur = [], []
    faces_by = {}
    # O amblemi 6 parcadan olustugu icin x araliklarina gore grupla
    parts = []
    used = set()
    adj = {}
    for f in full.f:
        for a in f:
            adj.setdefault(a, set()).update(f)
    for v0 in range(len(full.v)):
        if v0 in used:
            continue
        st, comp = [v0], set()
        while st:
            q = st.pop()
            if q in comp:
                continue
            comp.add(q)
            st.extend(adj.get(q, ()))
        used |= comp
        xs = [full.v[i][0] for i in comp]
        parts.append([min(xs), max(xs), comp])
    parts.sort(key=lambda p: p[0])
    groups = []
    for p in parts:
        if groups and p[0] < groups[-1][1] + 8:
            groups[-1][1] = max(groups[-1][1], p[1])
            groups[-1][2] |= p[2]
        else:
            groups.append([p[0], p[1], set(p[2])])
    m = bpy.data.materials.new("harf")
    nt = A.nodes_of(m)
    nt.nodes.clear()
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    e = nt.nodes.new("ShaderNodeEmission")
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(oi.outputs["Color"], e.inputs[0])
    nt.links.new(oi.outputs["Alpha"], e.inputs[1])
    nt.links.new(e.outputs[0], o.inputs[0])
    m.cycles.emission_sampling = "NONE"
    # "5"
    t, w, H = 21.5, 104, 100
    x5 = groups[-1][1] + 36 + 40
    five_pts = [(0, 0), (w - 13, 0), (w, 13), (w, 48), (w - 13, 61), (t, 61), (t, H - t), (w - 3, H - t), (w - 3, H), (0, H), (0, 61 - t),
                (w - t - 4, 61 - t), (w - t, 61 - t - 4), (w - t, t + 4), (w - t - 4, t), (0, t)]
    total = x5 + w - groups[0][0]
    shift = -(groups[0][0] + total / 2)
    obs = []
    for g in groups:
        idx = sorted(g[2])
        mp = {a: i for i, a in enumerate(idx)}
        v = [(full.v[a][0] + shift, full.v[a][1], full.v[a][2]) for a in idx]
        f = [tuple(mp[a] for a in q) for q in full.f if q[0] in mp]
        obs.append((v, f))
    n = len(five_pts)
    v = [(x + x5 + shift, yy - 50, 0) for x, yy in five_pts] + [(x + x5 + shift, yy - 50, 4) for x, yy in five_pts]
    f = [tuple(n + i for i in range(n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    obs.append((v, f))
    out = []
    for i, (v, f) in enumerate(obs):
        ob = A.mesh_obj(f"harf{i}", v, f, m, sharp=None)
        ob.rotation_euler.x = math.pi / 2
        ob.scale = (h, h, h)
        ob.location = (0, y, z)
        ob.color = (0.80, 0.88, 1.0, 0.0)
        ob.visible_diffuse = False
        out.append(ob)
    return out


# --------------------------------------------------------------- 1. perde: karanlik
@shot("S01", 2.0, step=1, h=603, spp=12)
def s01():
    """Kapali kapagin on kenarinda ilerleyen isik cizgisi"""
    L = A.build_laptop(Screen().img)
    A.set_screen(L, 0), A.rgb(L, strength=0)
    floor(.16)
    st = area("streak", (-4, -2.0, .9), (-4, -1.2, 0), .22, 30, (.78, .88, 1), sy=1.3)
    tp = area("top", (-1.5, .4, 2.4), (-1.0, -.6, 0), .5, 5, (.55, .68, 1), sy=2.6)
    cam = camera(85)

    def upd(t):
        k = t / 2
        x = lerp(-2.15, 2.7, (k * .5 + .5 * smooth(k)))
        st.location = (x, -2.15, .80)
        aim(st, (x * .75, -1.25, 0))
        st.data.energy = 36 * smooth(seg(t, .05, .45))
        tp.data.energy = 3.0 * smooth(seg(t, .5, 1.6))
        cam_move(cam, Vector((lerp(-2.62, -2.42, k), -2.02, .235)) + drift(t, .003, 1), (lerp(-.95, -.78, k), -1.18, -.035), f=1.5, focus=(lerp(-1.55, -1.05, k), -1.27, 0))
    return upd, []


@shot("S02", 2.0, step=1, h=603, spp=12)
def s02():
    """Arka kose: hava cikisi ve bakir petekler"""
    L = A.build_laptop(Screen().img)
    A.set_screen(L, 0), A.rgb(L, strength=0)
    floor(.16)
    st = area("sweep", (3.4, 2.6, .7), (1.2, 1.2, 0), .35, 26, (.80, .89, 1), sy=1.4)
    warm = area("warm", (1.4, 2.3, .02), (1.1, 1.2, -.02), .16, 2.2, (1, .62, .34), sy=.5)
    tp = area("top", (1.2, .2, 1.8), (1.2, 1.1, 0), .4, 3, (.55, .68, 1), sy=2.2)
    cam = camera(80)

    def upd(t):
        k = t / 2
        x = lerp(3.0, -.75, (k * .5 + .5 * smooth(k)))
        st.location = (x, 2.5, .72)
        aim(st, (lerp(1.7, .4, k), 1.25, -.02))
        warm.location.x = lerp(2.2, .5, smooth(k))
        aim(warm, (warm.location.x - .25, 1.2, -.03))
        warm.data.energy = 2.6 * smooth(seg(t, .1, .7))
        cam_move(cam, Vector((lerp(2.72, 2.52, k), lerp(2.36, 2.44, k), .345)) + drift(t, .003, 2), (lerp(1.22, 1.05, k), 1.2, -.035), f=1.7, focus=(1.35, 1.277, -.02))
    return upd, []


@shot("S03", 4.0, h=603, spp=10, seq=[*range(0, 24, 3), *range(24, 84), *range(84, 120, 3), 119])
def s03():
    """Kapak: isik LEGION yazisini ortaya cikarir"""
    L = A.build_laptop(Screen().img)
    A.set_screen(L, 0), A.rgb(L, strength=0)
    floor(.2)
    tint(L.M["lid"], (.026, .0275, .032)), tint(L.M["logo"], (.62, .66, .74), .12)
    soft = area("soft", (-4, -1.9, 1.6), (0, -.1, 0), 2.1, 60, (.80, .89, 1), sy=.62)
    edge = area("edge", (0, 1.9, .5), (0, .9, 0), 3.4, 3, (.5, .65, 1), sy=.10)
    cam = camera(58)

    def upd(t):
        k = t / 4
        # once belli belirsiz, 1.7 sn'den sonra yazinin uzerinden gecen guclu isik
        x = lerp(-3.3, .02, out_cubic(seg(t, .9, 3.2)))
        soft.location = (x, -1.75, 1.30)
        aim(soft, (x * .45, -.05, .05))
        soft.data.energy = lerp(2, 34, smooth(seg(t, .8, 2.0)))
        edge.data.energy = 3.4 * smooth(seg(t, 0, 1.0))
        cam_move(cam, Vector((lerp(.34, .10, k), lerp(2.25, 1.86, smooth(k)), lerp(1.72, 1.60, k))) + drift(t, .003, 3), (0, -.13, .06), f=3.5, focus=(0, -.15, .062))
    return upd, []


# --------------------------------------------------------------- 2. perde: uyanis
@shot("S04", 4.0, w=1600, h=900, spp=10, blur=True, seq=[*range(0, 44), *range(44, 60, 2), *range(60, 86), *range(86, 120, 3), 119])
def s04():
    """Kapak acilir, klavye tutusur, LEGION 5 arkada yanar"""
    S = Screen()
    L = A.build_laptop(S.img)
    floor(.17)
    H = halo((0, 9, 1.6), (9, 4.6), "#5A1230", .0)
    HB = halo((0, 8.8, .4), (12, 2.4), "#173A8C", .0, "halo2")
    LT = letters(.70, 2.7, 2.42)
    lamps = [area("rl", (-5.6, 2.6, 2.1), (0, .6, .6), .6, 0, (.55, .72, 1), sy=3.0), area("rr", (5.6, 2.6, 2.1), (0, .6, .6), .6, 0, (.62, .55, 1), sy=3.0)]
    key = area("key", (-.6, .1, 5.0), (0, -.3, 0), 2.6, 0, (.86, .92, 1), sy=1.2)
    fr = area("front", (0, -5.6, .42), (0, -1.2, -.05), 5.0, 0, (.80, .88, 1), sy=.12)
    cam = camera(42)

    def upd(t):
        op = 109 * out_back(seg(t, 0.02, 1.02) ** .82, .55)
        A.set_lid(L, op)
        A.set_screen(L, 1.25 * smooth(seg(t, .04, .45)))
        A.set_power(L, 5 * smooth(seg(t, .0, .2)))
        S.set(int(t * FPS) + 10)
        ig = seg(t, .28, 1.35)
        A.rgb(L, radius=.0 + 2.9 * out_cubic(ig), front=5.0 * (1 - smooth(seg(t, .8, 1.4))), strength=1.0 if ig > 0 else 0, phase=t * .16, cx=0, cy=.91)
        for i, o in enumerate(LT):
            t0 = 2.0 + i * .125
            k = seg(t, t0, t0 + .05)
            fl = 1 + 3.2 * math.exp(-max(0, t - t0) * 7) if t >= t0 else 0
            c = lerp((.55, .72, 1.0), (.90, .95, 1.0), seg(t, t0, t0 + .4))
            o.color = (*c, 1.15 * k * fl)
        g = smooth(seg(t, .1, 1.6))
        set_halo(H, .55 * g + .30 * smooth(seg(t, 2, 3)))
        set_halo(HB, .55 * g)
        for l in lamps:
            l.data.energy = 130 * g
        key.data.energy = 85 * smooth(seg(t, .3, 1.8))
        fr.data.energy = 15 * smooth(seg(t, .6, 2.0))
        k = io_cubic(seg(t, .25, 2.15))
        loc = lerp((-.72, -2.95, .50), (-.62, -6.75, 1.12), k)
        tgt = lerp((-.05, .25, .30), (0, .4, 1.03), k)
        loc = (loc[0] + .16 * seg(t, 2, 4), loc[1] + .30 * smooth(seg(t, 2, 4.4)), loc[2])
        cam_move(cam, Vector(loc) + drift(t, .006, 4), tgt, f=lerp(2.2, 8, k), focus=(0, .1, .2))
    return upd, [L.lid, cam]


@shot("S05", 2.0, w=1600, h=900, spp=9, blur=True, seq=[*range(0, 38), *range(38, 60, 2), 59])
def s05():
    """Laptop katmanlara ayrilir"""
    S = Screen()
    L = A.build_laptop(S.img)
    B = I.build_board(L.root)
    H = halo((-1.5, 11, .2), (11, 8), "#123063", .55)
    area("key", (-4, -3, 6), (0, 0, .4), 3, 380, (.9, .95, 1))
    area("rim", (4.4, 4.6, 3.6), (0, 0, .5), 2.6, 430, (.66, .80, 1), sy=1.3)
    area("l", (-5, 2.4, .8), (0, 0, 0), 1.8, 130, (.55, .68, 1), sy=.8)
    cam = camera(50)
    A.set_power(L, 4)

    def upd(t):
        k = out_expo(seg(t, .10, 1.25)) + .06 * seg(t, .6, 2)
        A.set_lid(L, 109)
        A.set_screen(L, 1.1)
        S.set(int(t * FPS) + 130)
        A.rgb(L, strength=1, phase=.64 + t * .16)
        L.deck_grp.location.z = 1.50 * k
        B.root.location.z = lerp(-.05, .02, k) - .14 * (1 - seg(t, .105, .13))      # kapaliyken borular klavyeden tasmasin
        L.tray_grp.location.z = -.95 * k
        for _, r in B.fans:
            r.rotation_euler.z = -t * 21
        an = math.radians(lerp(-41, -27, out_cubic(t / 2)))
        R = lerp(7.6, 10.5, out_expo(seg(t, .05, 1.2)))
        z = lerp(3.6, 5.2, out_expo(seg(t, .05, 1.2)))
        cam_move(cam, Vector((math.sin(an) * R - .1, -math.cos(an) * R, z)) + drift(t, .006, 5), (lerp(-.2, -1.10, smooth(seg(t, .1, 1.3))), .1, lerp(.5, .93, k)))
    return upd, [L.deck_grp, B.root, L.tray_grp, cam] + [r for _, r in B.fans]


# --------------------------------------------------------------- 3. perde: donanim
def board_wave(B, cx, cy, col, power, phase, period=.8, width=.085, falloff=-1.3):
    n = B.M["pcb"].node_tree.nodes
    for k, v in dict(cx=cx, cy=cy, power=power, phase=phase, period=period, width=width, falloff=falloff).items():
        n[k].outputs[0].default_value = v
    n["color"].outputs[0].default_value = hexc(col)


@shot("S06", 4.0, spp=9, seq=[*range(0, 66), *range(66, 120, 2), 119])
def s06():
    """i9-14900HX: 24 cekirdek sirayla yanar"""
    B = I.build_board(heatsink=False)
    cores = I.cpu_cores(B.cpu)
    key = area("key", (-1.5, 1.85, .95), (-.36, .5, 0), .9, 9, (.80, .90, 1), sy=.35)
    side = area("side", (.6, 1.4, .55), (-.3, .5, 0), .7, 3.5, (.45, .66, 1), sy=.16)
    gl = area("glow", (-.36, .5, .16), (-.36, .5, 0), .24, 0, hexc("#2F8CFF"), sy=.11)
    gl.visible_glossy = False
    cam = camera(75)
    f = Vector((-.355, .49, .022))

    def upd(t):
        lit = 0
        for i, o in enumerate(cores):
            t0 = .02 + i / 12.0
            if t >= t0:
                lit += 1
            fl = 1 + 2.4 * math.exp(-(t - t0) * 9) if t >= t0 else 0
            burst = 1.6 * math.exp(-max(0, t - 2.0) * 3.0) if t >= 2.0 else 0
            breathe = 1 + .12 * math.sin(t * 6 + i * .7) if t > 2.2 else 1
            o.color = (*hexc("#2E95FF" if i < 8 else "#19C3FF")[:3], .035 + (3.6 * fl * breathe + 7 * burst if t >= t0 else 0))
        r = lit / 24
        gl.data.energy = .55 * r + (1.8 * math.exp(-(t - 2) * 4) if t >= 2 else 0)
        board_wave(B, -.36, .5, "#2F8CFF", 2.0 + 9 * r + (16 * math.exp(-(t - 2) * 2.2) if t >= 2 else 0), t * .9, .75, .09, -1.25)
        k = t / 4
        an = math.radians(lerp(-44, -21, smooth(k)))
        R = lerp(1.04, 1.20, smooth(k))
        loc = f + Vector((math.sin(an) * R * .80, -math.cos(an) * R * .80, lerp(.50, .66, k)))
        cam_move(cam, loc + drift(t, .0018, 6), f + Vector((-.098, -.026, 0)), f=1.15, focus=f + Vector((0, -.01, 0)))
    return upd, []


@shot("S07", 4.0, spp=9, seq=[*range(0, 22), *range(22, 58, 2), *range(58, 66), *range(66, 72, 2), *range(72, 88), *range(88, 120, 2), 119])
def s07():
    """RTX 5070: isin izleme isinlari + 4 adet GDDR7"""
    B = I.build_board(heatsink=False)
    key = area("key", (1.5, 1.85, .95), (.36, .5, 0), .9, 9, (.88, 1, .82), sy=.35)
    side = area("side", (-.6, 1.4, .55), (.3, .5, 0), .7, 3.2, (.55, 1, .40), sy=.16)
    gl = area("glow", (.36, .5, .2), (.36, .5, 0), .30, 0, hexc("#7BE000"), sy=.3)
    gl.visible_glossy = False
    # isinlar: kaynaktan yongaya, oradan aynali yuzeyden seker
    m = A.emission("ray", hexc("#B4FF55"), 8.0)
    rays, rnd = [], random.Random(4)
    for i in range(6):
        me = bpy.data.meshes.new("ray")
        n = 8
        v = [(math.cos(2 * math.pi * j / n), math.sin(2 * math.pi * j / n), z) for z in (0, 1) for j in range(n)]
        fc = [(j, (j + 1) % n, n + (j + 1) % n, n + j) for j in range(n)]
        me.from_pydata(v, [], fc)
        me.materials.append(m)
        pr = []
        for q in range(2):
            o = bpy.data.objects.new(f"ray{i}{q}", me)
            bpy.context.scene.collection.objects.link(o)
            o.visible_diffuse = False
            pr.append(o)
        rays.append((pr, -.066 + i * .0264, rnd.uniform(.050, .068), math.radians(28 + (180 if i % 2 else 0) + rnd.uniform(-24, 24)), rnd.uniform(.50, 1.0), i))
    vram = []
    for i, (x, y) in enumerate(((27, 22), (45, 22), (62.5, 41), (62.5, 58))):
        w, h = (6, 7) if i > 1 else (7, 6)
        fm = Batch_frame(x - w - .7, x + w + .7, y - h - .7, y + h + .7, .5)
        mm = A.emission(f"vr{i}", hexc("#7BE000"), 0)
        A.mesh_obj(f"vrf{i}", fm[0], fm[1], mm, sharp=None)
        vram.append(mm)
    tint(B.M["sil"], (.045, .050, .055), .34)
    cam = camera(75)
    f = Vector((.36, .495, .022))

    def span(o, a, b, r):
        d = b - a
        o.location = a
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = d.to_track_quat("Z", "Y")
        o.scale = (r, r, d.length)

    def upd(t):
        on = smooth(seg(t, .05, .5))
        for pr, dx, dy, ph, el, i in rays:
            life = seg(t, .04 * i, .04 * i + .22)
            hit = Vector((.36 + dx + .02 * math.sin(t * 1.6 + ph), .5 + dy + .004 * math.cos(t * 1.3 + ph), .0216))
            a = ph + .22 * math.sin(t * (.9 + .13 * i) + i)
            d = Vector((math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)))
            src = hit + d * 2.6
            span(pr[0], src, src + (hit - src) * max(life, .001), .00062)
            rf = Vector((-d.x, -d.y, d.z))
            l2 = seg(t, .04 * i + .22, .04 * i + .45)
            if l2 <= 0:                                            # isin gelmeden yongada nokta parlamasin
                hit = hit + Vector((0, 0, 40))
            span(pr[1], hit, hit + rf * max(2.6 * l2, .0005), .00062)
        m.node_tree.nodes["E"].inputs[1].default_value = 8.0 * (1 + 1.6 * math.exp(-max(0, t - 2) * 4) * (t >= 2))
        gl.data.energy = .9 * on + (2.2 * math.exp(-(t - 2) * 4) if t >= 2 else 0)
        for i, q in enumerate(vram):
            t0 = 2.0 + i * .25
            q.node_tree.nodes["E"].inputs[1].default_value = (3.2 + 14 * math.exp(-(t - t0) * 6)) if t >= t0 else .0
        board_wave(B, .36, .5, "#76D600", 4.2 * on + (10 * math.exp(-(t - 2) * 2.2) if t >= 2 else 0), t * .9, .75, .09, -1.25)
        k = t / 4
        an = math.radians(lerp(42, 20, smooth(k)))
        R = lerp(1.06, 1.24, smooth(k))
        loc = f + Vector((math.sin(an) * R * .80, -math.cos(an) * R * .80, lerp(.54, .72, k)))
        cam_move(cam, loc + drift(t, .0018, 7), f + Vector((.135, -.022, 0)), f=1.15, focus=f + Vector((0, -.01, 0)))
    return upd, []


def Batch_frame(x0, x1, y0, y1, w, z=.05):
    v = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (x0 + w, y0 + w, z), (x1 - w, y0 + w, z), (x1 - w, y1 - w, z), (x0 + w, y1 - w, z)]
    return v, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


@shot("S08", 2.0, spp=8, blur=True, seq=[*range(0, 40), *range(40, 60, 2), 59])
def s08():
    """Iki DDR5 modulu yuvaya oturur"""
    B = I.build_board(heatsink=False)
    for o in [B.ssd, *B.ssd.children]:
        o.hide_render = True
    area("key", (-.9, 1.3, 1.4), (0, -.2, 0), 1.2, 24, (.86, .80, 1), sy=.45)
    side = area("side", (1.5, .3, .5), (0, -.2, 0), .7, 5, (.62, .30, 1), sy=.2)
    gl = area("glow", (0, -.36, .5), (0, -.36, 0), 1.5, 0, hexc("#8A3DFF"), sy=.12)
    gl.visible_glossy = False
    strip = []
    for x in (-37.5, 37.5):
        v, f = Batch_frame(x - 35.5, x + 35.5, -34.3, -33.7, .3, 5.25)
        mm = A.emission("st", hexc("#9A4DFF"), 0)
        A.mesh_obj("st", [(a, b - 4.0, c) for a, b, c in v], f, mm, sharp=None)
        strip.append(mm)
    lab = I.image_material("ramlab", I.label_texture(os.path.join(I.TEX, "ram.png"), [("DDR5", 50, 60, 190, None, A.F_BLACK), ("5600 MT/s", 760, 118, 104, (178, 160, 220), A.F_MED)], (1500, 330), (16, 12, 24)), .38)
    piv = []
    for i, r in enumerate(B.ram):
        p = A.empty(f"piv{i}", ((-37.5, 37.5)[i], -38, 3.2))
        r.parent = p
        r.location = (0, 17 * MM, 0)
        I.quad(f"lab{i}", -32, 32, -4.6, 8.0, 1.66, lab, r)
        piv.append(p)
    cam = camera(62)
    hits = (.5, 1.0)

    def upd(t):
        e = 0
        for i, p in enumerate(piv):
            t0 = hits[i]
            a = seg(t, t0 - .42, t0 - .13)
            q = in_cubic(seg(t, t0 - .13, t0))
            k = out_cubic(a)
            p.location = ((-37.5, 37.5)[i] * MM, lerp(1.1, -.38, k), lerp(1.7, .036, k))
            p.rotation_euler = (math.radians(lerp(30, 0, q) + (1 - k) * 34), 0, 0)
            hit = math.exp(-(t - t0) * 6) if t >= t0 else 0
            strip[i].node_tree.nodes["E"].inputs[1].default_value = (2.6 + 16 * hit) if t >= t0 else 0
            e += hit * 1.6 + (.30 if t >= t0 else 0)
        gl.data.energy = e * 1.5
        side.data.energy = 6 + 6 * e
        board_wave(B, 0, -.36, "#8A3DFF", (13 * math.exp(-max(0, t - 1.0) * 1.6) + 3) if t >= .5 else 0, (t - .5) * 1.1, .8, .10, -1.0)
        sh = sum(math.exp(-(t - h) * 11) * math.sin((t - h) * 70) if t >= h else 0 for h in hits) * .006
        k = t / 2
        cam_move(cam, Vector((lerp(-1.12, -.92, smooth(k)), lerp(-1.98, -1.86, k), lerp(1.34, 1.24, k) + sh)) + drift(t, .002, 8), (lerp(-.05, -.01, k), -.13, .02 + sh), f=2.0, focus=(-.02, -.24, .03))
    return upd, piv + [cam]


@shot("S09", 2.0, step=1, spp=8, blur=True)
def s09():
    """SSD yuvaya girer, veri akar"""
    B = I.build_board(heatsink=False)
    area("key", (.4, .9, 1.0), (1.15, -.18, 0), .8, 8, (1, .90, .78), sy=.3)
    side = area("side", (2.3, .1, .45), (1.2, -.2, 0), .5, 3.5, (1, .52, .16), sy=.16)
    gl = area("glow", (1.15, -.18, .3), (1.15, -.18, 0), .8, 0, hexc("#FF7A14"), sy=.2)
    gl.visible_glossy = False
    lab = I.image_material("ssdlab", I.label_texture(os.path.join(I.TEX, "ssd.png"), [("1 TB", 60, 70, 260, None, A.F_BLACK), ("NVMe SSD", 850, 96, 118, (255, 176, 110), A.F_MED), ("PCIe 4.0 x4", 850, 236, 88, (180, 160, 146), A.F_MED)], (1650, 450), (22, 16, 12)), .36)
    for o in B.ssd.children:
        if o.name.startswith("ssd_label"):
            o.data.materials[0] = lab
    p = A.empty("piv", (158, -18, 3.0))
    B.ssd.parent = p
    B.ssd.location = (-39 * MM, 0, 0)
    # veri cizgileri
    rnd = random.Random(9)
    st = []
    ms = [A.emission(f"dt{i}", hexc(c), 0) for i, c in enumerate(("#FF7A14", "#FFB45A", "#FFE6C8"))]
    for i in range(34):
        w, ln = rnd.uniform(.10, .30), rnd.uniform(8, 34)
        y = rnd.uniform(-41, -31) if rnd.random() < .5 else rnd.uniform(-4, 17)
        z = rnd.uniform(.3, 1.2) if rnd.random() < .7 else rnd.uniform(3, 8)
        v = [(-ln, y - w, z), (0, y - w, z), (0, y + w, z), (-ln, y + w, z)]
        o = A.mesh_obj(f"d{i}", v, [(0, 1, 2, 3)], ms[i % 3], sharp=None)
        o.visible_diffuse = False
        st.append((o, rnd.uniform(5.5, 10.5), rnd.uniform(0, 1.0)))
    cam = camera(60)
    HIT = .5

    def upd(t):
        k = out_cubic(seg(t, .02, HIT - .12))
        q = in_cubic(seg(t, HIT - .12, HIT))
        p.location = (lerp(-.4, 1.58, k), -.18, lerp(.95, .030, k))
        p.rotation_euler = (0, math.radians(lerp(20, 0, q)), 0)
        hit = math.exp(-(t - HIT) * 5) if t >= HIT else 0
        fl = seg(t, HIT, HIT + .25)
        for i, m_ in enumerate(ms):
            m_.node_tree.nodes["E"].inputs[1].default_value = (3.0, 4.5, 6.0)[i] * fl
        for o, v, ph in st:
            o.location.x = 2.4 - ((t * v * .55 + ph * 3.2) % 3.2)
            o.hide_render = t < HIT
        gl.data.energy = 3.2 * hit + .7 * fl
        side.data.energy = 3 + 8 * hit + 2 * fl
        board_wave(B, 1.58, -.18, "#FF8A1E", (16 * hit + 7) * fl, (t - HIT) * 1.8, .7, .11, -.8)
        kk = t / 2
        sh = (math.exp(-(t - HIT) * 11) * math.sin((t - HIT) * 70) if t >= HIT else 0) * .006
        cam_move(cam, Vector((lerp(.36, .52, smooth(kk)), lerp(-1.02, -.94, kk), lerp(.62, .55, kk) + sh)) + drift(t, .002, 9), (lerp(1.02, 1.00, kk), -.17, .02 + sh), f=1.5, focus=(1.05, -.22, .03))
    return upd, [p, cam] + [s[0] for s in st]


# --------------------------------------------------------------- 4. perde: ekran
@shot("S10", 4.0, w=1600, h=900, spp=9, seq=[*range(0, 12, 2), *range(12, 31), *range(32, 90, 2), *range(90, 120)])
def s10():
    """Zifiri karanlikta OLED: gunes dogar, kamera ekranin icine dalar"""
    S = Screen("dogus")
    L = A.build_laptop(S.img)
    floor(.13, (.008, .008, .010, 1))
    A.set_lid(L, 104)
    A.rgb(L, strength=0)
    e = area("edge", (0, 3.2, 2.6), (0, 1.2, 1.4), 4.2, 0, (.45, .6, 1), sy=.12)
    cam = camera(50)
    L.root.update_tag()
    bpy.context.view_layer.update()
    # ekranin merkezi ve normali (dalis icin)
    mw = L.panel.matrix_world
    c = sum((mw @ v.co for v in L.panel.data.vertices), Vector()) / 4
    n = (mw.to_3x3() @ L.panel.data.polygons[0].normal).normalized()
    if n.y > 0:
        n = -n
    # ekranin tam kadraji doldurdugu uzaklik (16:9 kadraj, 16:10 ekran -> genislige gore)
    fill = (A.SCR_W * MM) * 50 / 36 * .985

    def upd(t):
        S.set(round(t * FPS))
        A.set_screen(L, 1.35)
        A.rgb(L, strength=.55 * smooth(seg(t, 1.5, 2.4)), phase=.1 + t * .1)
        e.data.energy = 9 * smooth(seg(t, .9, 2.0))
        far = c + n * lerp(6.1, 5.5, smooth(seg(t, 0, 3.2))) + Vector((0, 0, -.62))
        k = smooth(seg(t, 2.95, 4.0)) ** 1.35
        loc = far.lerp(c + n * fill, k)
        tgt = (c + Vector((0, 0, -.36))).lerp(c, k)
        cam_move(cam, loc, tgt)
    return upd, []


# --------------------------------------------------------------- 5. perde: hizli kesmeler
def montage_laptop(sep=(), deg=109, img_i=60):
    S = Screen()
    L = A.build_laptop(S.img, separate_keys=sep)
    S.set(img_i)
    A.set_lid(L, deg)
    A.set_screen(L, 1.25)
    A.set_power(L, 5)
    A.rgb(L, strength=1.1)
    return S, L


@shot("M1", .5, step=1, spp=9, blur=True)
def m1():
    """WASD, W'ye basilir"""
    S, L = montage_laptop(("W", "A", "S", "D"))
    floor(.2)
    area("k", (-2.6, 1.0, 1.4), (-1.0, .3, 0), .9, 12, (.75, .85, 1), sy=.3)
    cam = camera(80)

    def upd(t):
        press = math.exp(-((t - .10) / .055) ** 2)
        L.keys["W"].location.z = -.011 * press
        A.rgb(L, phase=.30 + t * .5, radius=.02 + max(0, t - .08) * 9, cx=-1.098, cy=.456, front=4.0, strength=1.25)
        cam_move(cam, (lerp(-1.95, -1.88, t * 2), lerp(-.72, -.66, t * 2), .62), (-1.04, .36, 0), f=1.7, focus=(-1.09, .42, 0))
    return upd, [L.keys["W"], cam]


@shot("M2", .5, step=2, spp=9, blur=True)
def m2():
    """Klavye tam ustten, renk dalgasi"""
    S, L = montage_laptop()
    area("k", (-1.5, 2.5, 3.4), (0, .2, 0), 1.6, 26, (.75, .85, 1), sy=.6)
    cam = camera(50)

    def upd(t):
        A.rgb(L, phase=.2 + t * 1.5, freq=.26, slant=.6)
        cam_move(cam, (.02, .16, lerp(3.9, 3.35, out_cubic(t * 2))), (.02, .17, 0), roll=lerp(-7, -2, out_cubic(t * 2)))
        cam.rotation_euler = (0, 0, math.radians(lerp(-9, -3, out_cubic(t * 2))))
    return upd, [cam]


@shot("M3", .5, step=2, spp=9, blur=True)
def m3():
    """Alcak ve genis aci: klavyeden ekrana"""
    S, L = montage_laptop(deg=108, img_i=80)
    floor(.14)
    halo((3, 9, 1.4), (8, 5), "#6A1530", .7)
    area("rl", (-5.4, 2.2, 2.0), (0, .4, .4), .6, 120, (.52, .70, 1), sy=2.8)
    area("rr", (5.0, 2.6, 2.4), (0, .4, .4), .6, 120, (1, .50, .42), sy=2.8)
    L.M["screen"].node_tree.nodes["BSDF"].inputs["Specular IOR Level"].default_value = .02
    cam = camera(27)

    def upd(t):
        S.set(80 + int(t * FPS))
        A.rgb(L, phase=.55 + t * 1.0, strength=1.2)
        cam_move(cam, (lerp(-2.15, -1.80, t * 2), lerp(-2.30, -2.05, t * 2), lerp(.40, .52, t * 2)), (.10, .55, .62), roll=lerp(-5, -2, t * 2), f=5, focus=(-.9, -.1, .05))
    return upd, [cam]


@shot("M4", .5, step=2, spp=9, blur=True)
def m4():
    """Bakir borular ve donen fan"""
    B = I.build_board()
    area("k", (.75, 1.9, 1.5), (1.0, .6, 0), 1.2, 34, (1, .93, .86), sy=.5)
    area("b", (2.3, .9, 1.0), (1.14, .6, 0), .9, 26, (.38, .60, 1), sy=.5)
    area("c", (1.5, 2.3, .5), (1.14, .6, 0), .9, 16, (.55, .72, 1), sy=.2)
    cam = camera(55)

    def upd(t):
        for _, r in B.fans:
            r.rotation_euler.z = -t * 1.7
        board_wave(B, .36, .5, "#2F8CFF", 6, t * 1.4)
        cam_move(cam, (lerp(.22, .34, t * 2), lerp(-.62, -.50, t * 2), 1.12), (.98, .62, .02), f=2.6, focus=(1.0, .55, .04))
    return upd, [cam] + [r for _, r in B.fans]


@shot("M5", .5, step=2, spp=9, blur=True)
def m5():
    """Kamera ve ekran ust kenari"""
    S, L = montage_laptop(img_i=100)
    area("k", (.55, -1.7, 4.1), (0, 1.7, 2.1), 1.5, 60, (.78, .87, 1), sy=.7)
    area("bk", (0, 3.4, 3.2), (0, 1.8, 2.2), 1.8, 26, (.45, .62, 1), sy=.3)
    L.M["screen"].node_tree.nodes["BSDF"].inputs["Specular IOR Level"].default_value = .02
    cam = camera(78)
    bpy.context.view_layer.update()
    c = L.lid.matrix_world @ Vector((0, (-A.LID_D + 3.3) * MM, -2.7 * MM))
    led = A.emission("led", (1, 1, 1, 1), 14)
    A.mesh_obj("led", [(5.2, 0, 0), (6.1, 0, 0), (6.1, .9, 0), (5.2, .9, 0)], [(0, 3, 2, 1)], led, L.lid, sharp=None).location = (0, (-A.LID_D + 2.85) * MM, -2.86 * MM)

    def upd(t):
        S.set(100 + int(t * FPS))
        cam_move(cam, (lerp(-.60, -.48, t * 2), c.y - 1.02, c.z + .10), (c.x - .005, c.y, c.z - .035), f=1.5, focus=c)
    return upd, [cam]


@shot("M6", .5, step=2, spp=9, blur=True)
def m6():
    """Yan portlar"""
    S, L = montage_laptop()
    floor(.16)
    area("k", (-3.5, 1.25, .42), (-1.72, .1, -.03), 1.2, 20, (.84, .91, 1), sy=.5)
    area("b", (-2.7, .1, 1.5), (-1.7, .1, 0), .9, 12, (.55, .72, 1), sy=.25)
    cam = camera(75)

    def upd(t):
        A.rgb(L, phase=.7 + t * .5)
        cam_move(cam, (-2.86, lerp(-.62, -.46, t * 2), .15), (-1.70, lerp(.12, .20, t * 2), -.03), f=2.2, focus=(-1.7245, .15, -.04))
    return upd, [cam]


@shot("M7", .5, step=2, spp=9, blur=True)
def m7():
    """Guc tusu"""
    S, L = montage_laptop()
    area("k", (.9, 1.0, .9), (0, .9, 0), .5, 2.6, (.8, .88, 1), sy=.15)
    cam = camera(85)

    def upd(t):
        A.set_power(L, 3 + 20 * math.exp(-t * 7))
        A.rgb(L, phase=.4 + t * .5, radius=.03 + t * 5, cx=0, cy=.91, front=5, strength=1.2)
        cam_move(cam, (lerp(.30, .24, t * 2), lerp(.10, .14, t * 2), .40), (0, .86, 0), f=1.7, focus=(0, .90, 0))
    return upd, [cam]


@shot("M8", .5, step=1, spp=9, blur=True)
def m8():
    """Arkadan LEGION"""
    S, L = montage_laptop(deg=76)
    floor(.14)
    tint(L.M["lid"], (.030, .032, .037)), tint(L.M["logo"], (.70, .74, .82), .14)
    halo((0, -8, 1.2), (8, 4.2), "#7A1A2E", 1.1)
    sw = area("s", (3, 4.0, 2.4), (0, 1.4, 1.1), 1.9, 190, (.84, .91, 1), sy=2.2)
    area("rl", (-3.4, -.6, 2.4), (0, 1.2, 1.2), .4, 34, (1, .45, .30), sy=2.4)
    area("rr", (3.4, -.6, 2.4), (0, 1.2, 1.2), .4, 34, (1, .35, .45), sy=2.4)
    cam = camera(58)

    def upd(t):
        x = lerp(2.5, -.35, out_cubic(t * 2.1))
        sw.location = (x, 3.9, 2.35)
        aim(sw, (x * .3, .7, 1.1))
        cam_move(cam, (lerp(.95, .72, t * 2), lerp(4.45, 4.05, t * 2), 1.05), (0, .72, 1.08), f=3.4, focus=(0, .72, 1.1))
    return upd, [cam]


# --------------------------------------------------------------- 6. perde: final
@shot("S13", 7.0, w=1600, h=900, spp=10, seq=[*range(0, 19), *range(21, 210, 3), 209])
def s13():
    """Kahraman cekim: agir orbit"""
    S = Screen()
    L = A.build_laptop(S.img)
    floor(.15)
    H = halo((1.2, 10, 1.4), (8.5, 4.4), "#6A1530", .0)
    HB = halo((-1, 9.6, .2), (13, 2.2), "#16357F", .0, "halo2")
    A.set_lid(L, 109)
    A.set_power(L, 4)
    rl = area("rl", (-6.0, 2.8, 2.3), (0, .6, .6), .6, 0, (.52, .70, 1), sy=3.0)
    rr = area("rr", (6.6, 2.4, 2.4), (0, .6, .6), .7, 0, (1, .50, .42), sy=3.0)
    key = area("key", (-.6, .1, 5.2), (0, -.3, 0), 2.8, 0, (.88, .93, 1), sy=1.2)
    fr = area("front", (-2.4, -5.8, .42), (0, -1.2, -.05), 5.0, 0, (.80, .88, 1), sy=.12)
    cam = camera(50)

    def upd(t):
        g = smooth(seg(t, 0, .5))
        S.set(20 + int(t * FPS))
        A.set_screen(L, 1.3)
        A.rgb(L, strength=1.05, phase=.15 + t * .13)
        set_halo(H, 1.05 * g), set_halo(HB, .75 * g)
        rl.data.energy, rr.data.energy, key.data.energy, fr.data.energy = 230 * g, 250 * g, 140 * g, 26 * g
        an = math.radians(lerp(-33, -19, smooth(t / 7 * .92 + .04)))
        R = lerp(10.4, 9.8, smooth(t / 7))
        cam_move(cam, Vector((math.sin(an) * R - .1, -math.cos(an) * R, lerp(2.05, 2.30, t / 7))) + drift(t, .006, 13), (-1.30, .25, .84), f=9, focus=(0, .1, .3))
    return upd, []
