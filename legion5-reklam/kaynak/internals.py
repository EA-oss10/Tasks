"""Kasanin ici: anakart, i9, RTX 5070, RAM, SSD, sogutma, batarya."""
import math
import os
import random

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

from model import (F_BLACK, F_BOLD, F_MED, MM, Batch, emission, empty, hexc, link, loft, mesh_obj, nodes_of,
                   principled, rbox, ring, text_mesh_data, text_obj)

TEX = os.environ.get("LEGION_TEX", "/tmp/legion_tex")


# --------------------------------------------------------------- dokular
def pcb_texture(path, px=3072, seed=3, scale=1.0, keep=()):
    """R: yol, G: altin ped/delik, B: yol fazi, A yok. keep: (cx,cy,w,h) 0..1 bos birakilacak alanlar"""
    if os.path.exists(path):
        return path
    rnd = random.Random(seed)
    tr = Image.new("L", (px, px), 0)
    ph = Image.new("L", (px, px), 0)
    au = Image.new("L", (px, px), 0)
    dt, dp, da = ImageDraw.Draw(tr), ImageDraw.Draw(ph), ImageDraw.Draw(au)
    s = px / 3072 * scale
    # paralel yol demetleri, 45 derece kirilmali
    for _ in range(int(210 / scale)):
        x, y = rnd.uniform(0, px), rnd.uniform(0, px)
        a = rnd.choice(range(0, 360, 45))
        n, w = rnd.randint(3, 14), rnd.choice((3, 4, 4, 5)) * s
        pitch = w * rnd.choice((2.2, 2.6, 3.2))
        segs = [(a, rnd.uniform(200, 900) * s)]
        for _ in range(rnd.randint(1, 4)):
            a += rnd.choice((-45, 45))
            segs.append((a, rnd.uniform(120, 700) * s))
        phase = rnd.randint(30, 255)
        for i in range(n):
            off = (i - n / 2) * pitch
            pts, cx, cy = [], x, y
            for k, (ang, ln) in enumerate(segs):
                r = math.radians(ang)
                nx, ny = -math.sin(r), math.cos(r)
                if k == 0:
                    pts.append((cx + nx * off, cy + ny * off))
                cx += math.cos(r) * ln
                cy += math.sin(r) * ln
                if k + 1 < len(segs):
                    r2 = math.radians(segs[k + 1][0])
                    mx, my = -math.sin((r + r2) / 2), math.cos((r + r2) / 2)
                    c = math.cos((r2 - r) / 2)
                    pts.append((cx + mx * off / c, cy + my * off / c))
                else:
                    pts.append((cx + nx * off, cy + ny * off))
            dt.line(pts, fill=rnd.randint(190, 255), width=max(1, int(w)))
            dp.line(pts, fill=min(255, phase + i), width=max(1, int(w)) + 1)
            q = w * 1.5
            for p in (pts[0], pts[-1]):
                da.ellipse([p[0] - q, p[1] - q, p[0] + q, p[1] + q], fill=255)
                dt.ellipse([p[0] - q, p[1] - q, p[0] + q, p[1] + q], fill=0)
                da.ellipse([p[0] - q * .4, p[1] - q * .4, p[0] + q * .4, p[1] + q * .4], fill=0)
    for _ in range(int(1500 / scale)):
        x, y, q = rnd.uniform(0, px), rnd.uniform(0, px), rnd.choice((3, 4, 5, 7)) * s
        da.ellipse([x - q, y - q, x + q, y + q], fill=rnd.randint(150, 255))
        dt.ellipse([x - q * 1.5, y - q * 1.5, x + q * 1.5, y + q * 1.5], fill=0)
        da.ellipse([x - q * .4, y - q * .4, x + q * .4, y + q * .4], fill=0)
    for cx, cy, w, h in keep:
        for d in (dt, da):
            d.rectangle([(cx - w / 2) * px, (1 - cy - h / 2) * px, (cx + w / 2) * px, (1 - cy + h / 2) * px], fill=0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.png"
    Image.merge("RGB", (tr, au, ph)).save(tmp, compress_level=1)
    os.replace(tmp, path)
    return path


def core_texture(path, big=True, px=512, seed=1):
    """Tek cekirdegin ic yapisi: ince devre bloklari"""
    if os.path.exists(path):
        return path
    rnd = random.Random(seed)
    im = Image.new("L", (px, px), 0)
    d = ImageDraw.Draw(im)

    def split(x0, y0, x1, y1, depth):
        w, h = x1 - x0, y1 - y0
        if depth == 0 or min(w, h) < px * .055:
            m = 3
            v = rnd.choice((26, 38, 55, 80, 120, 205))
            d.rectangle([x0 + m, y0 + m, x1 - m, y1 - m], outline=min(255, v + 45), width=2, fill=v // 6)
            if rnd.random() < .7:
                st = rnd.choice((6, 8, 11))
                if rnd.random() < .5:
                    for q in range(int(x0) + m + 4, int(x1) - m, st):
                        d.line([q, y0 + m + 3, q, y1 - m - 3], fill=v, width=2)
                else:
                    for q in range(int(y0) + m + 4, int(y1) - m, st):
                        d.line([x0 + m + 3, q, x1 - m - 3, q], fill=v, width=2)
            return
        t = rnd.uniform(.32, .68)
        if w > h * rnd.uniform(.8, 1.25):
            split(x0, y0, x0 + w * t, y1, depth - 1)
            split(x0 + w * t, y0, x1, y1, depth - 1)
        else:
            split(x0, y0, x1, y0 + h * t, depth - 1)
            split(x0, y0 + h * t, x1, y1, depth - 1)

    split(0, 0, px - 1, px - 1, 6 if big else 4)
    d.rectangle([0, 0, px - 1, px - 1], outline=255, width=9 if big else 14)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.png"
    im.save(tmp, compress_level=1)
    os.replace(tmp, path)
    return path


def label_texture(path, lines, size=(1400, 440), bg=(10, 10, 12), fg=(235, 238, 245)):
    """RAM / SSD etiketi. lines: (yazi, x, y, punto, renk|None, font)"""
    im = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(im)
    for s, x, y, pt, col, f in lines:
        if s.startswith("#bar"):
            rnd = random.Random(5)
            q = x
            while q < x + pt:
                w = rnd.choice((2, 3, 5, 7))
                d.rectangle([q, y, q + w, y + 70], fill=fg)
                q += w + rnd.choice((3, 4, 6))
        else:
            d.text((x, y), s, font=ImageFont.truetype(f, pt), fill=col or fg)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.png"
    im.save(tmp, compress_level=1)
    os.replace(tmp, path)
    return path


# --------------------------------------------------------------- malzemeler
def pcb_material(name, tex, size_mm, center=(0, 0), base=(0.010, 0.012, 0.017, 1), trace=(0.035, 0.045, 0.065, 1)):
    """Devre karti + yollarda ilerleyen enerji dalgasi (dugumler: radius, width, power, color, cx, cy)"""
    m = bpy.data.materials.new(name)
    nt = nodes_of(m)
    N, L = nt.nodes, nt.links
    b = next(n for n in N if n.type == "BSDF_PRINCIPLED")
    tc = N.new("ShaderNodeTexCoord")
    mp = N.new("ShaderNodeMapping")
    s = 1 / (size_mm * MM)
    mp.inputs["Scale"].default_value = (s, s, 1)
    mp.inputs["Location"].default_value = (.5 - center[0] * MM * s, .5 - center[1] * MM * s, 0)
    im = N.new("ShaderNodeTexImage")
    im.image = bpy.data.images.load(tex, check_existing=True)
    im.image.colorspace_settings.name = "Non-Color"
    im.interpolation = "Linear"
    L.new(tc.outputs["Object"], mp.inputs[0])
    L.new(mp.outputs[0], im.inputs[0])
    sp = N.new("ShaderNodeSeparateColor")
    L.new(im.outputs[0], sp.inputs[0])

    def mix(a, bcol, f):
        q = N.new("ShaderNodeMix")
        q.data_type = "RGBA"
        L.new(f, q.inputs[0])
        for i, c in ((6, a), (7, bcol)):
            if isinstance(c, tuple):
                q.inputs[i].default_value = c
            else:
                L.new(c, q.inputs[i])
        return q.outputs[2]

    c = mix(base, trace, sp.outputs[0])
    c = mix(c, (0.85, 0.56, 0.22, 1), sp.outputs[1])
    L.new(c, b.inputs["Base Color"])
    L.new(sp.outputs[1], b.inputs["Metallic"])
    b.inputs["Roughness"].default_value = 0.34

    def val(n, v):
        q = N.new("ShaderNodeValue")
        q.name = n
        q.outputs[0].default_value = v
        return q.outputs[0]

    def mth(op, a, b_=None):
        q = N.new("ShaderNodeMath")
        q.operation = op
        for i, r in enumerate((a, b_)):
            if r is None:
                continue
            if isinstance(r, (int, float)):
                q.inputs[i].default_value = r
            else:
                L.new(r, q.inputs[i])
        return q.outputs[0]

    xyz = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Object"], xyz.inputs[0])
    dx = mth("SUBTRACT", xyz.outputs[0], val("cx", 0.0))
    dy = mth("SUBTRACT", xyz.outputs[1], val("cy", 0.0))
    d = mth("SQRT", mth("ADD", mth("MULTIPLY", dx, dx), mth("MULTIPLY", dy, dy)))
    d = mth("ADD", d, mth("MULTIPLY", sp.outputs[2], 0.35))
    # tekrarlayan halkalar: exp(-((frac(d/period - phase)-.5)/w)^2)
    fr = mth("FRACT", mth("SUBTRACT", mth("DIVIDE", d, val("period", 0.7)), val("phase", 0.0)))
    q = mth("DIVIDE", mth("SUBTRACT", fr, 0.5), val("width", 0.10))
    w = mth("EXPONENT", mth("MULTIPLY", mth("MULTIPLY", q, q), -1.0))
    fall = mth("EXPONENT", mth("MULTIPLY", d, val("falloff", -1.2)))
    e = mth("MULTIPLY", mth("MULTIPLY", mth("MULTIPLY", w, fall), sp.outputs[0]), val("power", 0.0))
    col = N.new("ShaderNodeRGB")
    col.name = "color"
    col.outputs[0].default_value = hexc("#2F8CFF")
    L.new(col.outputs[0], b.inputs["Emission Color"])
    L.new(e, b.inputs["Emission Strength"])
    m.cycles.emission_sampling = "NONE"
    return m


def core_material(name, tex):
    """Nesne rengi (Object Info) ile yanan cekirdek; alfa = guc"""
    m = bpy.data.materials.new(name)
    nt = nodes_of(m)
    N, L = nt.nodes, nt.links
    b = next(n for n in N if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (0.12, 0.13, 0.17, 1)
    b.inputs["Metallic"].default_value = 1.0
    b.inputs["Roughness"].default_value = 0.16
    t = N.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(tex, check_existing=True)
    t.image.colorspace_settings.name = "Non-Color"
    tc = N.new("ShaderNodeTexCoord")
    L.new(tc.outputs["UV"], t.inputs[0])
    oi = N.new("ShaderNodeObjectInfo")
    g = N.new("ShaderNodeMath")
    g.operation = "MULTIPLY"
    L.new(t.outputs[0], g.inputs[0])
    L.new(oi.outputs["Alpha"], g.inputs[1])
    L.new(oi.outputs["Color"], b.inputs["Emission Color"])
    L.new(g.outputs[0], b.inputs["Emission Strength"])
    m.cycles.emission_sampling = "NONE"
    return m


def image_material(name, path, rough=0.45, emit=0.0):
    m = bpy.data.materials.new(name)
    nt = nodes_of(m)
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(path, check_existing=True)
    nt.links.new(t.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    if emit:
        nt.links.new(t.outputs[0], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = emit
    m.cycles.emission_sampling = "NONE"
    b.name = "BSDF"
    return m


def quad(name, x0, x1, y0, y1, z, mat, parent=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(x0 * MM, y0 * MM, z * MM), (x1 * MM, y0 * MM, z * MM), (x1 * MM, y1 * MM, z * MM), (x0 * MM, y1 * MM, z * MM)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(name="UV")
    for i, c in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        uv.data[i].uv = c
    me.materials.append(mat)
    return link(bpy.data.objects.new(name, me), parent)


def make_materials():
    M = {}
    M["sub"] = principled("substrate", (0.006, 0.022, 0.030, 1), 0.0, 0.32)
    M["sub2"] = principled("substrate2", (0.008, 0.012, 0.010, 1), 0.0, 0.32)
    M["sil"] = principled("silicon", (0.20, 0.215, 0.26, 1), 1.0, 0.055)
    M["epoxy"] = principled("epoxy", (0.011, 0.011, 0.012, 1), 0.0, 0.42)
    M["cap"] = principled("cap", (0.42, 0.30, 0.20, 1), 0.0, 0.45)
    M["tin"] = principled("tin", (0.68, 0.69, 0.71, 1), 1.0, 0.26)
    M["gold"] = principled("igold", (0.95, 0.64, 0.26, 1), 1.0, 0.24)
    M["copper"] = principled("icopper", (0.85, 0.38, 0.20, 1), 1.0, 0.22)
    M["choke"] = principled("choke", (0.055, 0.057, 0.062, 1), 0.3, 0.45)
    M["blk"] = principled("iblack", (0.012, 0.012, 0.014, 1), 0.0, 0.42)
    M["batt"] = principled("batt", (0.016, 0.016, 0.019, 1), 0.0, 0.38)
    M["alu"] = principled("alu", (0.34, 0.35, 0.38, 1), 1.0, 0.30)
    M["ink"] = principled("ink", (0.55, 0.57, 0.62, 1), 0.0, 0.5)
    M["etch"] = principled("etch", (0.62, 0.64, 0.68, 1), 0.3, 0.55)
    return M


# --------------------------------------------------------------- parcalar
def smd_cluster(B_cap, B_tin, rnd, x0, x1, y0, y1, z, n, avoid=(), sizes=((1.0, .5), (1.6, .8), (2.0, 1.25))):
    """Minik direnc / kondansatorler: hizali kucuk siralar halinde"""
    boxes = [(p - .8, q + .8, r - .8, t + .8) for p, q, r, t in avoid]
    placed, tries = 0, 0
    while placed < n and tries < n * 12:
        tries += 1
        l, w = rnd.choice(sizes)
        horiz = rnd.random() < .5           # parca uzunlugu X yonunde mi
        cnt = rnd.choice((2, 3, 4, 4, 5, 6, 8))
        pitch = w + rnd.choice((.45, .6, .9))
        sx, sy = (l, pitch * cnt) if horiz else (pitch * cnt, l)
        x = round(rnd.uniform(x0, x1) / 2.0) * 2.0
        y = round(rnd.uniform(y0, y1) / 2.0) * 2.0
        bb = (x - .5, x + sx + .5, y - .5, y + sy + .5)
        if bb[1] > x1 or bb[3] > y1:
            continue
        if any(bb[0] < q and bb[1] > p and bb[2] < t and bb[3] > r for p, q, r, t in boxes):
            continue
        boxes.append(bb)
        h, e = w * .85, l * .24
        for i in range(cnt):
            if horiz:
                ya = y + i * pitch
                B_cap.box(x + e, x + l - e, ya, ya + w, z, z + h)
                B_tin.box(x, x + e, ya, ya + w, z, z + h * 1.03)
                B_tin.box(x + l - e, x + l, ya, ya + w, z, z + h * 1.03)
            else:
                xa = x + i * pitch
                B_cap.box(xa, xa + w, y + e, y + l - e, z, z + h)
                B_tin.box(xa, xa + w, y, y + e, z, z + h * 1.03)
                B_tin.box(xa, xa + w, y + l - e, y + l, z, z + h * 1.03)
        placed += cnt
    return boxes


def package(name, M, w, h, dw, dh, parent, sub="sub", seed=1, smd=70, text=None, die_text=None):
    """BGA islemci paketi: alttas + kondansatorler + ayna gibi silikon"""
    g = empty(name, parent=parent)
    loft(name + "_sub", rbox(-w / 2, w / 2, -h / 2, h / 2, 0, 1.35, .8, .08), M[sub], g)
    c, t = Batch(), Batch()
    rnd = random.Random(seed)
    m = 1.6
    smd_cluster(c, t, rnd, -w / 2 + m, w / 2 - m, -h / 2 + m, h / 2 - m, 1.35, smd,
                avoid=[(-dw / 2 - 2.2, dw / 2 + 2.2, -dh / 2 - 2.2, dh / 2 + 2.2)] + ([(-13, 13, -h / 2 + 2.2, -h / 2 + 8.4)] if text else []),
                sizes=((1.0, .5), (1.0, .5), (1.6, .8)))
    c.make(name + "_c", M["cap"], g, sharp=None)
    t.make(name + "_t", M["tin"], g, sharp=None)
    # alttaki dolgu + kalip
    loft(name + "_uf", [ring(-dw / 2 - .7, dw / 2 + .7, -dh / 2 - .7, dh / 2 + .7, .9, 1.35, 5), ring(-dw / 2 - .1, dw / 2 + .1, -dh / 2 - .1, dh / 2 + .1, .2, 1.75, 5)], M["epoxy"], g)
    loft(name + "_die", rbox(-dw / 2, dw / 2, -dh / 2, dh / 2, 1.4, 2.15, .12, .05), M["sil"], g)
    if text:
        o = text_obj(name + "_txt", text, 3.3, F_BOLD, M["ink"], g, res=5)
        o.location = (0, (-h / 2 + 5.3) * MM, 1.37 * MM)
    if die_text:
        for s, size, y in die_text:
            o = text_obj(name + "_dtxt" + s[:3], s, size, F_BLACK, M["etch"], g, res=5)
            o.location = (0, y * MM, 2.165 * MM)
    return g


def cpu_cores(parent, dw=24.6, dh=11.2, z=2.16):
    """i9-14900HX yerlesimi: 8 performans + 16 verimlilik cekirdegi. Yanma sirasiyla dondurur."""
    mp = core_material("pcore", core_texture(os.path.join(TEX, "pcore.png"), True, 512, 4))
    me_ = core_material("ecore", core_texture(os.path.join(TEX, "ecore.png"), False, 256, 9))
    out = []
    pw, ph = 3.15, 4.75
    x = -dw / 2 + .55
    for i in range(4):
        for j in (1, 0):
            x0 = x + i * (pw + .22)
            y0 = -dh / 2 + .55 + j * (ph + .6)
            out.append(quad(f"P{i}{j}", x0, x0 + pw, y0, y0 + ph, z, mp, parent))
    ex = x + 4 * (pw + .22) + .28
    es, eh = 1.88, 2.22
    for cl in range(2):
        for j in (1, 0):
            for a in range(2):
                for b in (1, 0):
                    x0 = ex + cl * (2 * es + .42) + a * (es + .10)
                    y0 = -dh / 2 + .55 + j * (ph + .6) + b * (eh + .31)
                    out.append(quad(f"E{cl}{j}{a}{b}", x0, x0 + es, y0, y0 + eh, z, me_, parent))
    for o in out:
        o.color = (*hexc("#2F9BFF")[:3], 0.0)
    return out


def sodimm(name, M, parent, label=True):
    """DDR5 SODIMM: 69.6 x 30 mm, on kenarda altin temaslar (-Y)"""
    g = empty(name, parent=parent)
    loft(name + "_pcb", rbox(-34.8, 34.8, -15, 15, -.6, .6, .8, .1), M["pcbdark"], g)
    chips, gold, c, t = Batch(), Batch(), Batch(), Batch()
    for i in range(4):
        x = -26.2 + i * 17.4 + (1.0 if i > 1 else -1.0)
        chips.loft(rbox(x - 5.2, x + 5.2, -5.5, 8.5, .6, 1.6, .5, .12))
    chips.loft(rbox(-3.4, 3.4, 2.2, 8.2, .6, 1.5, .4, .1))
    for i in range(130):
        x = -33.0 + i * .508
        if 3.0 < x < 6.0:
            continue
        gold.box(x, x + .34, -14.8, -12.4, .6, .66)
    smd_cluster(c, t, random.Random(11), -33, 33, -11.4, -7.0, .6, 60, sizes=((1.0, .5), (1.6, .8)))
    smd_cluster(c, t, random.Random(12), -33, 33, 10.2, 14, .6, 34, sizes=((1.0, .5), (1.6, .8)))
    chips.make(name + "_chips", M["epoxy"], g)
    gold.make(name + "_gold", M["gold"], g, sharp=None)
    c.make(name + "_c", M["cap"], g, sharp=None)
    t.make(name + "_t", M["tin"], g, sharp=None)
    return g


def m2_ssd(name, M, parent, label_mat=None):
    """M.2 2280 NVMe SSD, temaslar +X ucunda"""
    g = empty(name, parent=parent)
    loft(name + "_pcb", rbox(-40, 40, -11, 11, -.4, .4, .6, .08), M["pcbdark"], g)
    chips, gold, c, t = Batch(), Batch(), Batch(), Batch()
    chips.loft(rbox(-36, -19.5, -9.6, 9.6, .4, 1.5, .5, .12))
    chips.loft(rbox(-17.5, -1, -9.6, 9.6, .4, 1.5, .5, .12))
    chips.loft(rbox(2.5, 15.5, -6.5, 6.5, .4, 1.5, .5, .12))
    chips.loft(rbox(18.5, 27.5, -5.5, 5.5, .4, 1.3, .4, .1))
    for i in range(36):
        y = -9.4 + i * .5
        if 4.6 < y < 6.9:
            continue
        gold.box(36.2, 39.7, y, y + .32, .4, .46)
    smd_cluster(c, t, random.Random(21), 16, 35, -10, 10, .4, 46, avoid=[(18, 28, -6, 6)], sizes=((1.0, .5), (1.6, .8)))
    chips.make(name + "_chips", M["epoxy"], g)
    gold.make(name + "_gold", M["gold"], g, sharp=None)
    c.make(name + "_c", M["cap"], g, sharp=None)
    t.make(name + "_t", M["tin"], g, sharp=None)
    if label_mat:
        quad(name + "_label", -37, 29, -9.0, 9.0, 1.56, label_mat, g)
    return g


def fan(name, M, x, y, parent, r=35.0, s=39.0):
    g = empty(name, (x, y, 0), parent)
    n = 112

    def sq(a, q=1.0, rc=9.0):
        """merkezden a acisinda yuvarlatilmis kareye uzaklik"""
        c, d = abs(math.cos(a)), abs(math.sin(a))
        k = s - rc
        t = s / max(c, d)
        if min(c, d) * t > k:
            m = k * (c + d)
            t = m + math.sqrt(max(m * m - 2 * k * k + rc * rc, 0))
        return t * q

    an = [2 * math.pi * i / n for i in range(n)]
    up = lambda q, z: [(sq(a, q) * math.cos(a), sq(a, q) * math.sin(a), z) for a in an]
    circ = lambda rad, z: [(rad * math.cos(a), rad * math.sin(a), z) for a in an]
    v = [up(1, -9.5), up(1, -.4), up(.99, 0), circ(r + .5, 0), circ(r, -.5), circ(r, -9.0)]
    loft(name + "_house", v, M["blk"], g, cap0=False, cap1=True, sharp=30)
    rot = empty(name + "_rot", parent=g)
    B = Batch()
    B.loft([ring(-11, 11, -11, 11, 11, z, 10) for z in (-8, -.9)] + [ring(-10, 10, -10, 10, 10, -.4, 10)])
    hub = B.make(name + "_hub", M["alu"], rot, sharp=30)
    blades = Batch()
    nb = 53
    for i in range(nb):
        a = 2 * math.pi * i / nb
        pts = []
        for j in range(5):
            q = j / 4
            rr = 11 + (r - 1.4 - 11) * q
            aa = a + .42 * q ** 1.5
            pts.append((rr * math.cos(aa), rr * math.sin(aa)))
        for j in range(4):
            (xa, ya), (xb, yb) = pts[j], pts[j + 1]
            nx, ny = -(yb - ya), xb - xa
            ln = math.hypot(nx, ny)
            nx, ny = nx / ln * .16, ny / ln * .16
            o = len(blades.v)
            for z in (-7.5, -.9):
                blades.v += [(xa - nx, ya - ny, z), (xb - nx, yb - ny, z), (xb + nx, yb + ny, z), (xa + nx, ya + ny, z)]
            blades.f += [tuple(o + i_ for i_ in f) for f in ((4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7))]
    blades.make(name + "_blades", M["alu"], rot, sharp=None)
    return g, rot


def heatpipe(name, pts, mat, parent, r=3.6, flat=.42, z=0.0):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth, cu.bevel_resolution, cu.resolution_u = r * MM, 5, 14
    cu.use_fill_caps = True
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(len(pts) - 1)
    for p, bp in zip(pts, sp.bezier_points):
        bp.co = (p[0] * MM, p[1] * MM, 0)
        bp.handle_left_type = bp.handle_right_type = "AUTO"
    cu.materials.append(mat)
    ob = link(bpy.data.objects.new(name, cu), parent)
    ob.scale.z = flat
    ob.location.z = z * MM
    return ob


def build_board(parent=None, heatsink=True):
    """Kasanin icindeki tum montaj (patlatilmis gorunum icin). z=0 kart ust yuzeyi"""
    M = make_materials()
    tex = pcb_texture(os.path.join(TEX, "pcb_main.png"), 3072, 3, .62)
    M["pcb"] = pcb_material("pcb_main", tex, 340, (0, 30), base=(0.008, 0.011, 0.017, 1), trace=(0.030, 0.045, 0.075, 1))
    M["pcbdark"] = principled("pcbdark", (0.008, 0.012, 0.016, 1), 0.0, 0.34)
    R = type("Board", (), {})()
    R.M = M
    g = empty("board", parent=parent)
    R.root = g
    loft("pcb_a", rbox(-164, 164, -42, 17, -1.2, 0, 3, .1), M["pcb"], g)
    loft("pcb_b", rbox(-70, 70, 10, 97, -1.22, -.01, 3, .1), M["pcb"], g)
    # islemci + ekran karti
    R.cpu = package("cpu", M, 45, 37.5, 24.6, 11.2, g, "sub", 1, 74, text="CORE i9-14900HX")
    R.cpu.location = (-36 * MM, 50 * MM, 0)
    R.gpu = package("gpu", M, 38, 38, 17.4, 15.1, g, "sub2", 2, 74, die_text=(("RTX", 4.3, 2.4), ("5070", 4.3, -2.4)))
    R.gpu.location = (36 * MM, 50 * MM, 0)
    vr, chk, c, t = Batch(), Batch(), Batch(), Batch()
    for x, y, r in ((62.5, 58, 1), (62.5, 41, 1), (27, 22, 0), (45, 22, 0)):
        w, h = (6, 7) if r else (7, 6)
        vr.loft(rbox(x - w, x + w, y - h, y + h, 0, 1.1, .5, .12))
    for x, y in ((62.5, 58), (62.5, 41), (27, 22), (45, 22)):
        o = text_obj("vr_t", "GDDR7", 2.6, F_BOLD, M["ink"], g, res=4)
        o.location = (x * MM, y * MM, 1.115 * MM)
    slots = Batch()
    for x in (-37.5, 37.5):
        slots.loft(rbox(x - 36, x + 36, -41.5, -34.6, 0, 5.2, .6, .25))
        for e in (-36.6, 36.6):
            slots.loft(rbox(x + e - 1.0, x + e + 1.0, -35, -8, 0, 4.4, .5, .2))
    slots.loft(rbox(155.0, 162.5, -29.5, -6.5, 0, 4.6, .5, .25))
    slots.make("slots", M["blk"], g)
    for i in range(9):
        chk.loft(rbox(-66 + i * 15.2, -57 + i * 15.2, 80, 89, 0, 4.2, .8, .3))
    for i in range(4):
        chk.loft(rbox(-69, -61, 24 + i * 12, 33 + i * 12, 0, 4.2, .8, .3))
    rnd = random.Random(8)
    av = [(-60, -12, 29, 71), (15, 71, 14, 71), (-72, 70, 77, 93), (-72, -58, 22, 74), (-68, 70, 78, 91), (-76, 76, -39, -3), (76, 162, -32, -4), (-150, -92, -34, -6)]
    smd_cluster(c, t, rnd, -66, 66, 2, 78, 0, 230, av)
    smd_cluster(c, t, rnd, -160, 160, -39, 14, 0, 210, av)
    for x, y, w, h in ((-1, 33, 9, 9), (-4, 74, 7, 7), (90, 6, 11, 11), (-98, 5, 9, 9), (-134, 4, 7, 5), (134, 6, 7, 7), (2, 4, 6, 6)):
        vr.loft(rbox(x - w / 2, x + w / 2, y - h / 2, y + h / 2, 0, 1.0, .4, .12))
    vr.make("chips", M["epoxy"], g)
    chk.make("chokes", M["choke"], g)
    c.make("smd_c", M["cap"], g, sharp=None)
    t.make("smd_t", M["tin"], g, sharp=None)
    # RAM + SSD + kablosuz kart
    R.ram = [sodimm("ram0", M, g), sodimm("ram1", M, g)]
    R.ram[0].location = (-37.5 * MM, -21 * MM, 3.2 * MM)
    R.ram[1].location = (37.5 * MM, -21 * MM, 3.2 * MM)
    lab = image_material("ssd_lab_s", label_texture(os.path.join(TEX, "ssd_small.png"), [("1 TB", 60, 90, 210, None, F_BLACK), ("NVMe SSD", 640, 150, 120, (150, 160, 180), F_MED)]), .4)
    R.ssd = m2_ssd("ssd", M, g, lab)
    R.ssd.location = (119 * MM, -18 * MM, 3.0 * MM)
    wf = Batch()
    wf.loft(rbox(-134, -112, -31, -8, 0, 2.2, .8, .3))
    wf.make("wifi", M["tin"], g)
    # fanlar + petekler
    R.fans = [fan("fanL", M, -114, 60, g), fan("fanR", M, 114, 60, g)]
    for f, _ in R.fans:
        f.location.z = 4.5 * MM
    fins = Batch()
    for sx in (-1, 1):
        for i in range(52):
            x = sx * (77 + i * 1.45)
            fins.box(x - .16, x + .16, 101, 121, -5.5, 5.0)
    fins.make("bfins", M["copper"], g, sharp=None)
    # isi borulari + soguk plakalar
    R.sink = empty("sink", parent=g)
    if heatsink:
        for k, (dy, zz) in enumerate(((0, 4.4), (8.6, 4.4), (17.2, 4.4))):
            a = 40 + dy
            heatpipe(f"hp{k}", [(-150, 105 + k * 6.2), (-98, 104 + k * 6.2), (-69, 76 + k * 9), (-46, a + 2), (0, a), (46, a + 2), (69, 76 + k * 9), (98, 104 + k * 6.2), (150, 105 + k * 6.2)],
                     M["copper"], R.sink, z=zz)
        pl = Batch()
        pl.loft(rbox(-57, -15, 33, 67, 2.2, 3.2, 2, .2))
        pl.loft(rbox(16, 56, 33, 67, 2.2, 3.2, 2, .2))
        pl.make("plates", M["alu"], R.sink)
        sc = Batch()
        for x in (-55, -17, 18, 54):
            for y in (35, 65):
                sc.loft([ring(x - 1.9, x + 1.9, y - 1.9, y + 1.9, 1.9, z, 5) for z in (3.2, 4.4)] + [ring(x - 1.5, x + 1.5, y - 1.5, y + 1.5, 1.5, 4.8, 5)])
        sc.make("screws", M["tin"], R.sink, sharp=30)
    # batarya + hoparlor
    bt = Batch()
    for i in range(4):
        x = -117 + i * 58.6
        bt.loft(rbox(x, x + 57.6, -112, -47, -4.5, 1.2, 2.6, .8))
    bt.make("battery", M["batt"], g)
    R.batt_txt = text_obj("batt_t", "80 Wh", 15, F_BOLD, M["ink"], g)
    R.batt_txt.location = (-88 * MM, -80 * MM, 1.25 * MM)
    sp = Batch()
    for sx in (-1, 1):
        a, b = sorted((sx * 126, sx * 160))
        sp.loft(rbox(a, b, -112, -56, -4.5, 1.0, 4, .8))
        for i in range(7):
            sp.loft(rbox(a + 5, b - 5, -104 + i * 6.4, -101.5 + i * 6.4, 1.0, 1.5, 1, .2))
    sp.make("speakers", M["blk"], g)
    return R
