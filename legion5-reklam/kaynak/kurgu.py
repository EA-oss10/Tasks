"""Son kurgu: 3D kareler (dogrusal EXR) + isik/renk islemleri + yazilar -> video

python kurgu.py KARELER_KLASORU KURGU_KLASORU CIKTI.mkv [--parca i/n]
                [--yedek KLASOR]        eksik cekimler icin kucuk boy taslak kareler
                [--kareler a,b,c --png KLASOR] [--saniye a-b]
"""
import argparse
import glob
import importlib.util
import json
import math
import os
import re
import subprocess
from functools import lru_cache

import cv2
import numpy as np
import OpenEXR
import PyOpenColorIO as ocio
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(1)
FPS, W, H, SURE = 30, 1920, 1080, 44.0
BANT = 138                                     # acilistaki sinema bandi (px)
BURASI = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("kare")
ap.add_argument("kurgu")
ap.add_argument("cikti")
ap.add_argument("--yedek", default="")
ap.add_argument("--parca", default="0/1")
ap.add_argument("--kareler", default="")
ap.add_argument("--saniye", default="")
ap.add_argument("--png", default="")
ap.add_argument("--crf", default="11")
a_ = ap.parse_args()

CEKIM = json.load(open(os.path.join(a_.kurgu, "cekimler.json")))
SIRA = [("S01", 0), ("S02", 2), ("S03", 4), ("S04", 235 / 30), ("S05", 12), ("S06", 14), ("S07", 18), ("S08", 22), ("S09", 24), ("S10", 26), ("S11", 30)]
SIRA += [(f"M{i + 1}", 32 + i * .5) for i in range(8)] + [("S13", 36)]
# cekim basina pozlama ve parilti
POZ = dict(S01=1.35, S02=1.35, S03=1.0, S04=1.28, S05=1.08, S06=1.05, S07=1.05, S08=1.18, S09=1.12, S10=1.10, S11=1.0, S13=1.22,
           M1=1.1, M2=1.1, M3=1.1, M4=1.0, M5=1.05, M6=1.1, M7=1.1, M8=1.1)
PARILTI = dict(S03=.035, S06=.11, S07=.12, S09=.12, S10=.10, S11=.22)


# ------------------------------------------------------------------ egriler
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def seg(t, a, b):
    return clamp((t - a) / (b - a))


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def out_expo(x):
    x = clamp(x)
    return 1.0 if x >= 1 else 1 - 2 ** (-10 * x)


def out_quint(x):
    return 1 - (1 - clamp(x)) ** 5


def in_cubic(x):
    return clamp(x) ** 3


def lerp(a, b, k):
    return a + (b - a) * k


# ------------------------------------------------------------------ 3D kareler
def kod(x):
    return np.log1p(np.maximum(x, 0) * 24.0)


def dekod(y):
    return np.expm1(np.maximum(y, 0)) / 24.0


def exr(p):
    with OpenEXR.File(p) as f:
        return f.channels()["RGB"].pixels.astype(np.float32)


_dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


class Cekim:
    def __init__(s, ad):
        s.ad, s.bilgi = ad, CEKIM[ad]
        d = os.path.join(a_.kare, ad)
        var = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(d + "/*.exr") if re.fullmatch(r"\d{4}\.exr", os.path.basename(f)))
        s.tam = var == s.bilgi["kareler"]
        if not s.tam:
            if not a_.yedek:
                raise SystemExit(f"{ad}: eksik kare var ({len(var)}/{len(s.bilgi['kareler'])})")
            d = os.path.join(a_.yedek, ad)
            var = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(d + "/*.exr") if re.fullmatch(r"\d{4}\.exr", os.path.basename(f)))
        s.d, s.var = d, var
        s.bellek, s.akis = {}, {}

    def oku(s, f):
        if f not in s.bellek:
            if len(s.bellek) > 2:
                s.bellek.pop(min(s.bellek))
            s.bellek[f] = kod(exr(f"{s.d}/{f:04d}.exr"))
        return s.bellek[f]

    def al(s, u):
        """u: cekim ici kare numarasi -> log kodlu goruntu"""
        v = s.var
        u = clamp(u, v[0], v[-1])
        i = max(k for k, f in enumerate(v) if f <= u)
        if v[i] == u and (i + 1 >= len(v) or v[i + 1] - v[i] == 1):
            return s.oku(v[i])
        if i + 1 >= len(v):
            return s.oku(v[i])
        f0, f1 = v[i], v[i + 1]
        if f1 - f0 > 1:                        # ara kareler hep ayni yumusaklikta olsun
            u = min(u + .5, f1)
        return s.ara(f0, f1, (u - f0) / (f1 - f0))

    def ara(s, f0, f1, k):
        A, B = s.oku(f0), s.oku(f1)
        if k <= 0:
            return A
        if k >= 1:
            return B
        h, w = A.shape[:2]
        if (f0, f1) not in s.akis:
            s.akis.clear()
            kk = .5 if w > 900 else 1.0
            g = [cv2.resize(np.clip(q.mean(2) * 90, 0, 255).astype(np.uint8), None, fx=kk, fy=kk, interpolation=cv2.INTER_AREA) for q in (A, B)]
            F = [_dis.calc(g[0], g[1], None), _dis.calc(g[1], g[0], None)]
            s.akis[(f0, f1)] = [cv2.resize(cv2.GaussianBlur(q, (0, 0), 1.5), (w, h), interpolation=cv2.INTER_LINEAR) / kk for q in F]
        F01, F10 = s.akis[(f0, f1)]
        gx, gy = izgara(w, h)
        t0 = -(1 - k) * k * F01 + k * k * F10
        t1 = (1 - k) ** 2 * F01 - k * (1 - k) * F10
        wa = cv2.remap(A, gx + t0[..., 0], gy + t0[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        wb = cv2.remap(B, gx + t1[..., 0], gy + t1[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        d = np.clip(np.abs(wa - wb).mean(2) / .35, 0, 1)          # uyusmayan yerde yakin kareye yaslan
        kk = lerp(k, 0.0 if k < .5 else 1.0 if k > .5 else .5, d)[..., None]
        return wa * (1 - kk) + wb * kk


@lru_cache(4)
def izgara(w, h):
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return x, y


# ------------------------------------------------------------------ darbeler: kamera sarsintisi, yakinlasma, isik patlamasi
DARBE = [(8.0, 1.0), (10.875, .45), (12.0, .7), (14.0, .35), (16.0, .8), (18.0, .4), (20.0, .7), (22.5, .55), (23.0, .7), (24.5, .7),
         (30.0, .5), (31.0, .6), (36.0, .9), (42.0, .5)] + [(32 + i * .5, .55) for i in range(8)]


def darbe(t):
    z, x, y, r, p = 1.0, 0.0, 0.0, 0.0, 1.0
    for i, (t0, g) in enumerate(DARBE):
        d = t - t0
        if 0 <= d < 1.2:
            e = math.exp(-d * 9)
            z += .040 * g * e
            s = g * math.exp(-d * 10) * (t0 not in (30.0,))
            x += 7 * s * math.sin(2 * math.pi * 9.7 * d + i)
            y += 8 * s * math.cos(2 * math.pi * 8.3 * d + i * 2)
            r += .22 * s * math.sin(2 * math.pi * 7.1 * d + i * 3)
            p += 1.1 * g * math.exp(-d * 13)
    return z, x, y, r, p


def yerlestir(img, h_out, z, dx, dy, rot):
    """Tek ornekleme ile buyutme + yakinlasma + sarsinti"""
    h, w = img.shape[:2]
    s = W / w * z
    c, sn = math.cos(math.radians(rot)) * s, math.sin(math.radians(rot)) * s
    M = np.array([[c, -sn, W / 2 + dx - c * (w - 1) / 2 + sn * (h - 1) / 2], [sn, c, h_out / 2 + dy - sn * (w - 1) / 2 - c * (h - 1) / 2]], np.float64)
    return cv2.warpAffine(img, M, (W, h_out), flags=cv2.INTER_LANCZOS4 if w > 900 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def kenar_yumusat(g):
    """Yalniz cok sert kenarlardaki (parlak harf, ekran cercevesi) tirtigi giderir; dokuya dokunmaz"""
    b = cv2.GaussianBlur(g, (0, 0), .95)
    m = np.abs(g - b).max(2)
    m = cv2.dilate(np.clip((m - .10) / .30, 0, 1), np.ones((3, 3), np.uint8))
    buyuk_ = np.clip((cv2.GaussianBlur(g.max(2), (0, 0), 6) - .75) / .6, 0, 1)      # klavye harfleri gibi kucuk isiklar keskin kalsin
    m = cv2.GaussianBlur(m * buyuk_, (0, 0), .8)[..., None]
    return g + (b - g) * m


def dalis(img, u):
    """S10 sonu: kamera hizlanarak pelerinin siyahina dalar; bulaniklik gercek hizla orantili (180 derece obturator)"""
    k = clamp((u - 88) / 31)
    if k <= 0:
        return img
    S = math.exp(1.90 * k ** 2.4)
    g = 1.90 * 2.4 * k ** 1.4 / 31 * .55
    h, w = img.shape[:2]
    cx, cy = .56 * w, .62 * h
    for adim, n in ((g, 7), (g / 7, 6)):                           # iki gecis: 42 ornek, basamak gorunmez
        out = np.zeros_like(img)
        for i in range(n):
            s = (S if adim is g else 1.0) * (1 + adim * (i / (n - 1) - .5))
            M = np.array([[s, 0, cx * (1 - s)], [0, s, cy * (1 - s)]])
            out += cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img = out / n
    return img


def parilti(x, g):
    """Parlak yerlerden yayilan yumusak isik; siyahlara dokunmaz"""
    L = x.max(2)
    k = np.clip((L - .25) / 1.1, 0, 1)
    d = cv2.resize(np.minimum(x, 14) * (k * k * (3 - 2 * k))[..., None], (W // 2, x.shape[0] // 2), interpolation=cv2.INTER_AREA)
    kat = [d]
    for _ in range(5):
        kat.append(cv2.pyrDown(kat[-1]))
    agir = (.10, .16, .20, .22, .18, .14)
    u = kat[-1] * agir[-1]
    for i in range(4, -1, -1):
        u = cv2.pyrUp(u, dstsize=(kat[i].shape[1], kat[i].shape[0])) + kat[i] * agir[i]
    return x + cv2.resize(u, (W, x.shape[0]), interpolation=cv2.INTER_LINEAR) * g * 3.2


@lru_cache(1)
def renk():
    kok = os.path.dirname(importlib.util.find_spec("bpy").origin)
    c = ocio.Config.CreateFromFile(glob.glob(kok + "/*/datafiles/colormanagement/config.ocio")[0])
    v = ocio.LegacyViewingPipeline()
    v.setDisplayViewTransform(ocio.DisplayViewTransform(src=c.getRoleColorSpace("scene_linear"), display="sRGB", view="AgX"))
    v.setLooksOverrideEnabled(True)
    v.setLooksOverride("AgX - Medium High Contrast")
    return v.getProcessor(c).getOptimizedCPUProcessor(ocio.OPTIMIZATION_GOOD)


def tonla(x):
    x = np.ascontiguousarray(x, np.float32)
    renk().applyRGB(x)
    return np.clip(x, 0, 1, out=x)


# ------------------------------------------------------------------ yazi
YOL = {"siyah": "ArchivoExpanded-Black.ttf", "kalin": "ArchivoExpanded-Bold.ttf", "orta": "ArchivoExpanded-Medium.ttf"}
SS = 4
BEYAZ = (.957, .969, .988)


@lru_cache(64)
def satir(metin, font, boy):
    """Harf maskeleri (SS kat buyuk) + konumlari"""
    f = ImageFont.truetype(os.path.join(BURASI, "fonts", YOL[font]), boy * SS)
    ust, alt = int(boy * SS * .98), int(boy * SS * .30)
    g = []
    for i, c in enumerate(metin):
        x = f.getlength(metin[:i + 1]) - f.getlength(c)
        if c == " ":
            continue
        l, t, r, b = f.getbbox(c, anchor="ls")
        im = Image.new("L", (max(1, r - l + 4), max(1, b - t + 4)), 0)
        ImageDraw.Draw(im).text((2 - l, 2 - t), c, font=f, fill=255, anchor="ls")
        g.append((np.asarray(im), x + l - 2, t - 2, i))
    return g, f.getlength(metin) / SS, ust, alt


def en(metin, font, boy):
    return satir(metin, font, boy)[1]


def yaz(im, metin, font, boy, x, y, p=lambda i: 1.0, q=lambda i: 0.0, alfa=1.0, renk_=BEYAZ, iz=0.0, isik=None):
    """im uzerine yazar. y: taban cizgisi. p: harf giris (0..1, alttan kayar), q: harf cikis (0..1, uste kayar)
    iz: harf arasi (px), isik: fonksiyon(x dizisi) -> yatay saydamlik"""
    if alfa <= 0:
        return
    g, gen, ust, alt = satir(metin, font, boy)
    h = ust + alt
    n = len(metin)
    x0 = int(math.floor(x)) - 4
    w = int((gen + max(0, iz) * n + 12))
    tuval = np.zeros((math.ceil(h / SS) * SS, w * SS), np.uint8)
    bos = True
    for m, gx, gy, i in g:
        a, b = p(i), q(i)
        if a <= 0 or b >= 1:
            continue
        X = int(round((x - x0) * SS + gx + iz * i * SS))
        Y = int(round(ust + gy + (1 - a) * h - b * h))
        y0, y1 = max(0, Y), min(tuval.shape[0], Y + m.shape[0])
        x0_, x1_ = max(0, X), min(tuval.shape[1], X + m.shape[1])
        if y1 <= y0 or x1_ <= x0_:
            continue
        r = tuval[y0:y1, x0_:x1_]
        np.maximum(r, m[y0 - Y:y1 - Y, x0_ - X:x1_ - X], out=r)
        bos = False
    if bos:
        return
    A = cv2.resize(tuval, (w, tuval.shape[0] // SS), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    if isik is not None:
        A *= isik(np.arange(w, dtype=np.float32) + x0)[None]
    bas(im, A * alfa, x0, int(round(y - ust / SS)), renk_)


def bas(im, A, x, y, renk_=BEYAZ):
    h, w = A.shape
    a, b, c, d = max(0, y), min(im.shape[0], y + h), max(0, x), min(im.shape[1], x + w)
    if b <= a or d <= c:
        return
    A = A[a - y:b - y, c - x:d - x][..., None]
    r = im[a:b, c:d]
    r *= 1 - A
    r += A * np.array(renk_, np.float32)


def buyuk(im, metin, font, boy, cx, y, olcek=1.0, alfa=1.0, renk_=BEYAZ, sol=False):
    """Tek parca, olceklenen dev yazi (cx: orta; sol=True ise sol kenar)"""
    g, gen, ust, alt = satir(metin, font, boy)
    tuval = np.zeros((ust + alt, int(gen * SS) + 8 * SS), np.uint8)
    for m, gx, gy, i in g:
        X, Y = int(round(gx)) + 4 * SS, max(0, ust + gy)
        r = tuval[Y:Y + m.shape[0], X:X + m.shape[1]]
        np.maximum(r, m[:r.shape[0], :r.shape[1]], out=r)
    w, h = int(tuval.shape[1] / SS * olcek), int(tuval.shape[0] / SS * olcek)
    A = cv2.resize(tuval, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    bas(im, A * alfa, int(round(cx - 4 * olcek if sol else cx - w / 2)), int(round(y - ust / SS * olcek)), renk_)


@lru_cache(16)
def perde(x0, y0, x1, y1, yum):
    """Yazi arkasini koyultan yumusak maske"""
    m = np.zeros((H // 4, W // 4), np.float32)
    cv2.rectangle(m, (x0 // 4, y0 // 4), (x1 // 4, y1 // 4), 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), yum / 4, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]


def karart(im, kutu, yum, g):
    if g > .003:
        im *= 1 - g * perde(*kutu, yum)


def harf(t, t0, ara=.018, sure=.42):
    return lambda i: out_quint((t - t0 - i * ara) / sure)


def cik(t, t1, ara=.008, sure=.20):
    return lambda i: in_cubic((t - t1 - i * ara) / sure)


def logo(im, x, y, w, alfa=1.0, acik=None):
    A = logo_maske(int(w))
    if acik is not None:
        A = A * acik(np.arange(A.shape[1], dtype=np.float32) / A.shape[1])[None]
    bas(im, A * alfa, int(x), int(y - A.shape[0]))


@lru_cache(4)
def logo_maske(w):
    m = cv2.imread(os.path.join(a_.kurgu, "legion5.png"), 0)
    return cv2.resize(m, (w, round(m.shape[0] * w / m.shape[1])), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


SOL, BASLIK = 104, 104


def yazilar(im, t):
    # ---- 1. perde
    if t < 2.0:
        karart(im, (-400, -400, 700, 270), 70, 1.0)                    # sol ustteki odak disi arka cikinti
    if .5 < t < 4.0:
        on, son = lerp(SOL - 260, SOL + 1250, seg(t, .55, 1.75)), lerp(SOL - 260, SOL + 1250, seg(t, 3.15, 3.95))
        yaz(im, "Bazıları takım kurar.", "kalin", 62, SOL + 16, BANT + 196, iz=lerp(0, 1.5, seg(t, .5, 4)),
            isik=lambda x: np.clip((on - x) / 240, 0, 1) * np.clip((x - son) / 240, 0, 1))
    if 4.0 <= t < 6.4:
        m = "Bazıları tek başına lejyondur."
        gen = en(m, "kalin", 74)
        iz = lerp(0, 1.6, seg(t, 4, 6.2))
        x = W / 2 - (gen + iz * len(m)) / 2
        on = lerp(x - 260, x + gen + 340, seg(t, 4.05, 4.85))
        # yaziyi kapaktan gecen isik siler (sagdan sola): sinir, isigin kadrajdaki sol kenarini izler
        son = np.interp(t, (5.0, 5.067, 5.2, 5.333, 5.467, 5.6, 5.8, 5.9), (2000, 1690, 1350, 1010, 765, 575, 330, 230))
        yaz(im, m, "kalin", 74, x, H / 2 + 24, iz=iz, isik=lambda q: np.clip((on - q) / 240, 0, 1) * np.clip((son - q) / 260, 0, 1))
    # ---- 2. perde
    if 12.0 <= t < 14.0:
        yaz(im, "Kaputu", "siyah", 116, SOL, 560, harf(t, 12.25), cik(t, 13.72))
        yaz(im, "açalım.", "siyah", 116, SOL, 684, harf(t, 12.37), cik(t, 13.76))
    if 14.0 <= t < 18.0:
        g = smooth(seg(t, 14.0, 14.3)) * (1 - smooth(seg(t, 17.75, 17.98)))
        karart(im, (-200, 660, 760, 1300), 160, .66 * g)
        yaz(im, "i9-14900HX", "siyah", BASLIK, SOL - 3, 822, harf(t, 14.0), cik(t, 17.72))
        n = int(clamp((t - 14.02) * 12 + 1, 0, 24))
        if n >= 1:
            q = cik(t, 17.76)
            yaz(im, f"{n} çekirdek" if t < 16.0 else "24 çekirdek,", "kalin", 54, SOL, 894, harf(t, 14.02, 0, .25), q)
            if t >= 16.0:
                yaz(im, "emrinde.", "kalin", 54, SOL + en("24 çekirdek, ", "kalin", 54), 894, harf(t, 16.0, .012, .3), q)
        yaz(im, "32 iş parçacığı", "orta", 34, SOL, 956, harf(t, 16.5, .008), cik(t, 17.80, .004), .82)
        yaz(im, "5,8 GHz’e kadar turbo hız", "orta", 34, SOL, 1003, harf(t, 16.75, .008), cik(t, 17.80, .004), .82)
    if 18.0 <= t < 22.0:
        g = smooth(seg(t, 18.0, 18.3)) * (1 - smooth(seg(t, 21.75, 21.98)))
        karart(im, (-200, 700, 760, 1300), 160, .76 * g)
        yaz(im, "RTX 5070", "siyah", BASLIK, SOL - 3, 822, harf(t, 18.0), cik(t, 21.72))
        yaz(im, "Gerçeğe en yakın ışık.", "kalin", 54, SOL, 894, harf(t, 19.0, .012), cik(t, 21.76))
        yaz(im, "8 GB GDDR7 bellek", "orta", 34, SOL, 956, harf(t, 20.0, .008), cik(t, 21.80, .004), .86)
        yaz(im, "DLSS 4 ve ışın izleme", "orta", 34, SOL, 1003, harf(t, 20.5, .008), cik(t, 21.80, .004), .86)
    if 22.4 <= t < 24.0:
        g = smooth(seg(t, 22.4, 22.7)) * (1 - smooth(seg(t, 23.8, 24.0)))
        x = W - SOL - en("32 GB DDR5", "siyah", BASLIK)
        karart(im, (int(x) - 40, 850, 2200, 1300), 160, .72 * g)
        q = cik(t, 23.80, .004, .16)
        yaz(im, "16" if t < 23.0 else "32", "siyah", BASLIK, x, 926, harf(t, 22.5 if t < 23 else 22.98, 0, .22), q)
        yaz(im, "GB DDR5", "siyah", BASLIK, x + en("32 ", "siyah", BASLIK), 926, harf(t, 22.52, .010, .3), q)
        yaz(im, "Hepsi açık kalsın.", "kalin", 54, x + 3, 998, harf(t, 23.05, .008, .3), cik(t, 23.80, .003, .16))
    if 24.4 <= t < 26.0:                                              # "1 TB" zaten SSD'nin uzerinde yaziyor
        g = smooth(seg(t, 24.4, 24.7)) * (1 - smooth(seg(t, 25.8, 26.0)))
        karart(im, (-200, 860, 1150, 1300), 150, .80 * g)
        q = cik(t, 25.80, .003, .16)
        m = "Yükleniyor… "
        yaz(im, m, "siyah", 84, SOL - 2, 990, harf(t, 24.55, .008, .26), q)
        yaz(im, "bitti.", "siyah", 84, SOL - 2 + en(m, "siyah", 84), 990, harf(t, 25.0, .008, .22), q)
    if 26.2 <= t < 29.2:
        m, n = "2.5K OLED", "Siyah, gerçekten siyah."
        yaz(im, n, "kalin", 64, W / 2 - en(n, "kalin", 64) / 2, 985, harf(t, 26.32, .012, .5), cik(t, 27.32, .004, .18))
        yaz(im, m, "siyah", BASLIK, W / 2 - en(m, "siyah", BASLIK) / 2, 934, harf(t, 27.5, .02, .45), alfa=1 - smooth(seg(t, 28.75, 29.0)))
    # ---- 165 Hz
    if 30.0 <= t < 32.0:
        q = 1 - smooth(seg(t, 30.92, 31.0))
        yaz(im, "60 Hz", "siyah", 84, SOL, 210, harf(t, 30.0, .01, .25), alfa=.55 * q)
        yaz(im, "165 Hz", "siyah", 84, SOL, 664, harf(t, 30.05, .01, .25), alfa=q)
        if t >= 31.0:
            k = out_expo(seg(t, 31.0, 31.5))
            buyuk(im, "165 Hz", "siyah", 330, W / 2, 610, lerp(1.35, 1.0, k) + .03 * seg(t, 31.0, 32), seg(t, 30.98, 31.08))
            m = "Göz kırpma."
            yaz(im, m, "kalin", 84, W / 2 - en(m, "kalin", 84) / 2, 760, harf(t, 31.25, .010, .3))
    # ---- hizli kesmeler
    for i, m in enumerate(("OYNA.", "ÜRET.", "YAYINLA.", "KAZAN.")):
        t0 = 32.0 + i
        if t0 <= t < t0 + 1:
            karart(im, (-200, 760, 1100, 1300), 150, .55)
            k = out_expo(seg(t, t0, t0 + .30))
            buyuk(im, m, "siyah", 236, SOL - 10, 980, lerp(1.22, 1.0, k) + .015 * (t - t0), sol=True)
    # ---- final
    if t >= 36.0:
        a = 1 - smooth(seg(t, 43.25, 43.85))
        karart(im, (1860, 560, 2600, 1500), 110, .85)                  # sag kenardaki lamba yansimasi
        karart(im, (-300, 200, 640, 900), 170, .45 * smooth(seg(t, 36.0, 36.5)))
        k = seg(t, 36.0, 36.55)
        logo(im, SOL - 2, 404, 560, a, lambda x: np.clip(k * 1.6 - x + .02, 0, .25) * 4)
        yaz(im, "Tek başına", "siyah", 82, SOL - 3, 536, harf(t, 37.0, .02, .5), alfa=a)
        yaz(im, "bir lejyon.", "siyah", 82, SOL - 3, 626, harf(t, 37.25, .02, .5), alfa=a)
        for i, m in enumerate(("Intel Core i9-14900HX", "GeForce RTX 5070", "32 GB DDR5 bellek", "1 TB SSD", "2.5K OLED ekran, 165 Hz")):
            yaz(im, m, "orta", 33, SOL, 720 + i * 48, harf(t, 38.5 + i * .25, .006, .4), alfa=.84 * a)


# ------------------------------------------------------------------ 165 Hz sahnesi (2D, ayni isik modeli)
@lru_cache(1)
def mizrak():
    """Pilum silueti: ince sap, demir kol, piramit uc"""
    k = 4
    w, h = 940, 92
    m = np.zeros((h * k, w * k), np.uint8)
    c = h / 2
    P = [[(0, c - 4.8), (560, c - 6.0), (560, c + 6.0), (0, c + 4.8)], [(545, c - 12), (598, c - 12), (620, c - 4), (620, c + 4), (598, c + 12), (545, c + 12)],
         [(612, c - 3.8), (830, c - 3.0), (830, c + 3.0), (612, c + 3.8)], [(808, c), (836, c - 16), (937, c), (836, c + 16)]]
    for p in P:
        cv2.fillPoly(m, [np.round(np.array(p) * k * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    g = np.linspace(.35, 1.0, w, dtype=np.float32) ** 1.4
    g[840:] *= 1.8
    return m * g[None]


def ekle(x, sp, X, Y, r):
    """sp isik maskesini (alt piksel hassas) ekler"""
    h, w = sp.shape
    ix, iy = int(math.floor(X)), int(math.floor(Y))
    M = np.array([[1, 0, X - ix], [0, 1, Y - iy]], np.float64)
    s = cv2.warpAffine(sp, M, (w + 1, h + 1), flags=cv2.INTER_LINEAR)
    a, b, c, d = max(0, iy), min(x.shape[0], iy + h + 1), max(0, ix), min(x.shape[1], ix + w + 1)
    if b > a and d > c:
        x[a:b, c:d] += s[a - iy:b - iy, c - ix:d - ix][..., None] * np.array(r, np.float32)


def s11(u):
    t = u / FPS
    x = np.zeros((H, W, 3), np.float32)
    sp = mizrak()
    hiz = 3050.0                                   # px / sn (agir cekim)
    sicak, soguk = np.array((1.0, .36, .09)), np.array((.50, .56, .66))
    if t < 1.0:
        g = 1 - smooth(seg(t, .90, 1.0))
        for Y, hz, r in ((330, 60, soguk), (790, 165, sicak)):
            d = 330.0 * 60 / hz                    # iki tazeleme arasinda alinan yol: gercek oran 165/60
            for tur in (0, 1):
                bas_ = -940 - 320 + hiz * t - tur * 2250
                kk = math.floor(bas_ / d)
                for j in range(int(1500 / d), -1, -1):
                    X = (kk - j) * d
                    if -960 < X < W:
                        gg = math.exp(-j * d / 430.0) * (1.0 if j == 0 else .42 * (d / 330.0) ** .55)
                        ekle(x, sp, X, Y - 46, r * 2.6 * gg * g)
    else:
        q = t - 1.0
        rnd = np.random.default_rng(5)
        for i in range(26):                        # lejyonun mizrak yagmuru
            Y = rnd.uniform(30, 1050)
            v = rnd.uniform(2500, 4300)
            t0 = rnd.uniform(-.42, .70)
            z = rnd.uniform(.35, 1.0)
            X = -940 + v * (q - t0)
            if X < -940 or X > W + 700:
                continue
            for j in range(9):
                ekle(x, sp, X - j * v / 165 * .55, Y - 46, sicak * 1.9 * z * math.exp(-j / 3.2) * (.45 if j else 1.0))
    return kod(x)


# ------------------------------------------------------------------ tane, vinyet
@lru_cache(1)
def taneler():
    r = np.random.default_rng(11)
    out = []
    for _ in range(5):
        g = cv2.GaussianBlur(r.standard_normal((H + 64, W + 64)).astype(np.float32), (0, 0), .62)
        out.append(g / g.std())
    return out


@lru_cache(1)
def vinyet():
    x, y = izgara(W, H)
    r = np.sqrt(((x - W / 2) / (W / 2)) ** 2 * .9 + ((y - H / 2) / (H / 2)) ** 2 * .75)
    v = np.clip((r - .55) / .85, 0, 1)
    return (1 - .34 * v * v * (3 - 2 * v))[..., None]


def s04_kare(n):
    """Guc tusu sessizlikte yanar, ekran tam darbede (8,0) parlar; LEGION 5 harfleri 10,0'da muzikle yeniden bulusur"""
    d = n - 235
    if d <= 44:
        return d
    if n < 300:
        q = d - 44
        return 44 + q - q * q * 5 / 441
    return n - 240


CK = {}


def kare(n):
    t = n / FPS
    ad, t0 = max(((k, s) for k, s in SIRA if s <= t + 1e-6), key=lambda q: q[1])
    im = np.zeros((H, W, 3), np.float32)
    poz_genel = (1 - smooth(seg(t, 7.40, 7.50))) if n < 235 else (1 - smooth(seg(t, 42.0, 43.0)))
    if ad not in CK:
        CK.clear()
        CK[ad] = None if ad == "S11" else Cekim(ad)
    if poz_genel > 0:
        u = n - round(t0 * FPS)
        g = s11(u) if ad == "S11" else CK[ad].al(s04_kare(n) if ad == "S04" else u)
        z, dx, dy, r, p = darbe(t)
        bant = n < 235
        ho = H - 2 * BANT if bant else H
        if ad == "S10":
            g = dalis(g, u)
        if g.shape[1] > 900 and ad != "S11":
            g = kenar_yumusat(g)
        g = yerlestir(g, ho, z, dx, dy, r)
        x = dekod(g) * (POZ.get(ad, 1.0) * p * poz_genel)
        x = parilti(x, PARILTI.get(ad, .09))
        x = tonla(x)
        s = cv2.GaussianBlur(x, (0, 0), 1.1)
        x = np.clip(x + (x - s) * .38, 0, 1)                           # hafif keskinlik
        im[(H - ho) // 2:(H - ho) // 2 + ho] = x
        im *= vinyet()
        if 235 <= n < 254:                                              # bantlar darbeyle acilir
            b = int(round(BANT * (1 - out_quint((t - 8.0) / .42))))
            if b:
                im[:b] = 0
                im[H - b:] = 0
    yazilar(im, t)
    # tane: yalniz isikli yerde; tam siyah, tam siyah kalir (OLED)
    L = im.mean(2)
    r = np.random.default_rng(n)
    ox, oy = r.integers(0, 64, 2)
    g = taneler()[n % 5][oy:oy + H, ox:ox + W]
    k = np.clip(L / .035, 0, 1) * (1 - .55 * np.clip(L, 0, 1))
    im += (g * k * (1.15 / 255))[..., None]
    out = np.clip(im * 255 + (r.random((H, W, 1), np.float32) - .5) * (L[..., None] > .002), 0, 255)
    return (out + .5).astype(np.uint8)


def main():
    N = int(SURE * FPS)
    if a_.kareler:
        liste = [int(q) for q in a_.kareler.split(",")]
    elif a_.saniye:
        p, q = (float(v) for v in a_.saniye.split("-"))
        liste = list(range(int(p * FPS), int(q * FPS)))
    else:
        i, n = (int(q) for q in a_.parca.split("/"))
        liste = list(range(N * i // n, N * (i + 1) // n))
    if a_.png:
        os.makedirs(a_.png, exist_ok=True)
        for n in liste:
            cv2.imwrite(f"{a_.png}/{n:04d}.jpg", kare(n)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
            print("K", n, flush=True)
        return
    ff = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", a_.crf, "-threads", "1",
                           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", a_.cikti], stdin=subprocess.PIPE)
    for k, n in enumerate(liste):
        ff.stdin.write(kare(n).tobytes())
        if k % 30 == 0:
            print("K", n, flush=True)
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg hatasi")
    print("BITTI", a_.cikti, len(liste), flush=True)


if __name__ == "__main__":
    main()
