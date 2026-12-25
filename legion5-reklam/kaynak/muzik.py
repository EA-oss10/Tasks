"""Reklam muzigi + ses efektleri: tamami koddan sentezlenir (ornek/sample yok, telifsiz).

python muzik.py cikti.wav        120 BPM, re minor, 44 sn, 48 kHz stereo
"""
import sys

import numpy as np
from numba import njit
from scipy import signal
from scipy.io import wavfile

SR = 48000
DUR = 44.0
N = int(SR * DUR)
BEAT = 0.5
rng = np.random.default_rng(14900)


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


# ------------------------------------------------------------ temel yapi taslari
_tabs = []
for _k in range(11):                       # bant sinirli testere dalgasi tablolari
    _f = 20 * 2 ** _k
    _h = max(1, int(SR * 0.45 / (_f * 2)))
    _p = np.arange(2048) / 2048
    _t = np.zeros(2048)
    for _n in range(1, min(_h, 900) + 1):
        _t += np.sin(2 * np.pi * _n * _p) / _n
    _tabs.append(np.append(_t, _t[0]) * 2 / np.pi)


def saw(freq, n, ph=0.0):
    f = np.broadcast_to(np.asarray(freq, float), (n,))
    k = int(np.clip(np.floor(np.log2(max(f.max(), 20.1) / 20)), 0, 10))
    p = (np.cumsum(f) / SR + ph) % 1.0
    return np.interp(p * 2048, np.arange(2049), _tabs[k])


def sine(freq, n, ph=0.0):
    f = np.broadcast_to(np.asarray(freq, float), (n,))
    return np.sin(2 * np.pi * (np.cumsum(f) / SR + ph))


def noise(n):
    return rng.standard_normal(n)


@njit(cache=True)
def svf(x, fc, q, mode):
    """Zamanla degisen durum degiskenli filtre. mode 0: LP, 1: BP, 2: HP"""
    y = np.empty_like(x)
    a = b = 0.0
    for i in range(len(x)):
        g = np.tan(np.pi * min(fc[i], 21000.0) / 48000.0)
        k = 1.0 / q
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        v3 = x[i] - b
        v1 = a1 * a + a2 * v3
        v2 = b + a2 * a + a3 * v3
        a = 2 * v1 - a
        b = 2 * v2 - b
        y[i] = v2 if mode == 0 else (v1 if mode == 1 else x[i] - k * v1 - v2)
    return y


def filt(x, fc, q=0.707, mode="lp"):
    m = {"lp": 0, "bp": 1, "hp": 2}[mode]
    f = np.ascontiguousarray(np.broadcast_to(np.asarray(fc, float), (x.shape[-1],)))
    if x.ndim == 2:
        return np.stack([svf(np.ascontiguousarray(c), f, q, m) for c in x])
    return svf(np.ascontiguousarray(x), f, q, m)


def tt(n):
    return np.arange(n) / SR


def ad(n, a, d, c=1.0):
    """hizli atak + ustel sonus"""
    t = tt(n)
    return np.minimum(1, t / max(a, 1e-4)) * np.exp(-np.maximum(0, t - a) / d) ** c


def fade(x, a=0.002, r=0.01):
    n = x.shape[-1]
    w = np.ones(n)
    i, j = min(n, int(a * SR)), min(n, int(r * SR))
    if i:
        w[:i] *= np.linspace(0, 1, i)
    if j:
        w[-j:] *= np.linspace(1, 0, j)
    return x * w


def pan(x, p=0.0):
    a = (p + 1) * np.pi / 4
    return np.stack([x * np.cos(a), x * np.sin(a)]) * 1.2


class Bus:
    def __init__(self):
        self.x = np.zeros((2, N + SR * 8))

    def add(self, s, t, g=1.0, p=0.0):
        if s.ndim == 1:
            s = pan(s, p)
        i = int(round(t * SR))
        if i < 0:
            s, i = s[:, -i:], 0
        e = min(self.x.shape[1], i + s.shape[1])
        if e > i:
            self.x[:, i:e] += s[:, :e - i] * g


low, drums, bass, synth, fx, verb, dly = (Bus() for _ in range(7))


# ------------------------------------------------------------ vurmalilar
def kick(f1=47, d=.30, drive=2.2, click=.5):
    n = int(.55 * SR)
    t = tt(n)
    f = f1 + 150 * np.exp(-t / .022) + 40 * np.exp(-t / .07)
    b = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / d) * np.minimum(1, t / .0008)
    c = filt(noise(n), 3200, .8, "hp") * np.exp(-t / .005) * click * 1.6 + np.sin(2 * np.pi * np.cumsum(190 + 900 * np.exp(-t / .006)) / SR) * np.exp(-t / .022) * click
    return fade(np.tanh((b + c * .5) * drive) / np.tanh(drive), .0005, .05)


def snare(d=.15, tone=196):
    n = int(.5 * SR)
    t = tt(n)
    b = np.sin(2 * np.pi * np.cumsum(tone + 90 * np.exp(-t / .012)) / SR) * np.exp(-t / .075)
    w = filt(filt(noise(n), 900, .7, "hp"), 9500, .7, "lp") * np.exp(-t / d)
    m = filt(noise(n), 1900, 1.2, "bp") * np.exp(-t / .05)
    return fade(np.tanh((b * .9 + w * .42 + m * .55) * 1.6), .0005, .06)


def clap():
    n = int(.4 * SR)
    t = tt(n)
    e = sum(np.where(t >= q, np.exp(-(t - q) / .006), 0) for q in (0, .011, .021)) + np.where(t >= .03, np.exp(-(t - .03) / .09), 0)
    return fade(filt(filt(noise(n), 1100, .9, "hp"), 7800, .7) * e * .5, .0005, .05)


def hat(d=.03, f=7500):
    n = int((d * 6 + .02) * SR)
    x = filt(noise(n), f, .8, "hp")
    met = sum(np.sign(sine(q, n)) for q in (4180, 5430, 6290, 8410)) * .10
    return fade((x * .6 + filt(met, 7000, .8, "hp")) * np.exp(-tt(n) / d), .0004, .01)


def crash(d=1.3):
    n = int(d * 3 * SR)
    t = tt(n)
    out = []
    for _ in range(2):
        x = filt(noise(n), 4200, .6, "hp") * .5
        x += filt(sum(np.sign(sine(q * (1 + rng.uniform(-.01, .01)), n)) for q in (2730, 3410, 4570, 5290, 6830)) * .06, 5000, .7, "hp")
        out.append(x * np.exp(-t / d))
    return fade(np.stack(out), .001, .3)


def boom(f0=95, f1=31, d=1.5, drive=1.7):
    n = int(d * 3 * SR)
    t = tt(n)
    f = f1 + (f0 - f1) * np.exp(-t / .16)
    b = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / d)
    nz = filt(noise(n), 60 + 2600 * np.exp(-t / .09), .7) * np.exp(-t / .26) * .9
    return fade(np.tanh((b + nz) * drive) / np.tanh(drive), .001, .4)


def metal(base=310, d=.9, k=9):
    n = int(d * 4 * SR)
    t = tt(n)
    x = np.zeros((2, n))
    for i in range(k):
        f = base * (1 + i * 1.37 + .21 * i * i * .4) * rng.uniform(.98, 1.02)
        if f > 15000:
            break
        x += pan(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * np.exp(-t / (d / (1 + i * .45))) / (1 + i * .5), rng.uniform(-.8, .8))
    return fade(x * .4, .0006, .1)


def click(f=(1250, 2420, 3900), d=.016, body=140):
    """Mekanik klik (RAM / SSD yuvaya oturur, tusa basilir)"""
    n = int(.22 * SR)
    t = tt(n)
    x = sum(np.sin(2 * np.pi * q * t) * np.exp(-t / (d * (1.4 - .25 * i))) for i, q in enumerate(f)) * .5
    x += filt(noise(n), 2600, 1.0, "bp") * np.exp(-t / .006) * 1.2
    x += np.sin(2 * np.pi * np.cumsum(body + 120 * np.exp(-t / .01)) / SR) * np.exp(-t / .05) * 1.0
    return fade(np.tanh(x * 1.4), .0003, .03)


# ------------------------------------------------------------ sentezler
def growl(m, dur, cut=1500, d=.13, drive=3.0, wob=None, res=1.3):
    """Bozulmus testere bas"""
    n = int(dur * SR)
    t = tt(n)
    f = mtof(m)
    x = sum(saw(2 * f * 2 ** (c / 1200), n, rng.random()) for c in (-13, 0, 11)) / 3
    x += .45 * saw(f, n, rng.random()) + .28 * saw(4 * f * 2 ** (7 / 1200), n, rng.random())
    e = 150 + 1.7 * cut * (np.exp(-t / d) if wob is None else (.5 - .5 * np.cos(2 * np.pi * wob * t)) ** 1.3)
    x = np.tanh(filt(x, e, res) * drive)
    x = filt(x, 6500, .7)
    s = np.sin(2 * np.pi * f * t)
    return fade(x * .80 + np.tanh(s * 1.4) * .40, .003, .025)


def pluck(m, dur=.5, cut=4200, d=.11, w=.5):
    n = int(dur * SR)
    t = tt(n)
    f = mtof(m)
    x = saw(f, n, rng.random()) * .6 + saw(f * 1.004, n, rng.random()) * .5 - w * saw(f, n, .5) * .3
    return fade(filt(x, 240 + cut * np.exp(-t / d), 1.5) * np.exp(-t / (d * 2.6)), .001, .02)


def bell(m, d=.5):
    n = int(d * 5 * SR)
    t = tt(n)
    f = mtof(m)
    return fade((np.sin(2 * np.pi * f * t + 1.6 * np.exp(-t / .12) * np.sin(2 * np.pi * f * 3.01 * t)) * np.exp(-t / d)
                 + .3 * np.sin(2 * np.pi * f * 2.0 * t) * np.exp(-t / (d * .5))) * .6, .001, .08)


def pad(notes, dur, c0=400, c1=1800, a=.6, r=.8, voices=6, spread=14):
    n = int((dur + r) * SR)
    t = tt(n)
    L, R = np.zeros(n), np.zeros(n)
    for m in notes:
        for i in range(voices):
            f = mtof(m) * 2 ** (rng.uniform(-spread, spread) / 1200) * (1 + .0016 * np.sin(2 * np.pi * rng.uniform(.1, .5) * t + rng.uniform(0, 6)))
            s = saw(f, n, rng.random())
            p = -1 + 2 * i / (voices - 1)
            L += s * np.cos((p + 1) * np.pi / 4)
            R += s * np.sin((p + 1) * np.pi / 4)
    x = np.stack([L, R]) / (len(notes) * voices) ** .62
    cut = c0 + (c1 - c0) * np.clip(t / dur, 0, 1) ** 1.4
    e = np.clip(t / a, 0, 1) ** 1.3 * np.clip((dur + r - t) / r, 0, 1) ** 1.3
    return filt(filt(x, cut, .8), 130, .7, "hp") * e


def brass(notes, dur, bright=2600, a=.05, drive=1.8, r=.6):
    """Film fragmani tarzi 'braam'"""
    n = int((dur + r) * SR)
    t = tt(n)
    L, R = np.zeros(n), np.zeros(n)
    dip = 1 - .025 * np.exp(-t / .06)
    for m in notes:
        for i, c in enumerate((-11, -4, 5, 12)):
            s = saw(mtof(m) * 2 ** (c / 1200) * dip, n, rng.random())
            if i % 2:
                R += s
                L += s * .35
            else:
                L += s
                R += s * .35
    x = np.stack([L, R]) / (len(notes) * 4) ** .7
    cut = 160 + bright * np.minimum(1, t / a) * np.exp(-t / (dur * .75))
    x = np.tanh(filt(x, cut, 1.0) * drive)
    e = np.minimum(1, t / .012) * np.clip((dur + r - t) / (r + dur * .35), 0, 1)
    return x * e * .8


def riser(dur, f0=250, f1=9000, tone=(38, 62), pw=2.4):
    n = int(dur * SR)
    k = tt(n) / dur
    fc = f0 * (f1 / f0) ** (k ** 1.2)
    x = np.stack([filt(noise(n), fc, 1.6, "bp") for _ in range(2)]) * .9
    m = tone[0] + (tone[1] - tone[0]) * k ** 1.5
    s = sum(saw(mtof(m) * q, n, rng.random()) for q in (1, 1.007, 1.5)) / 3
    trem = .6 + .4 * np.sin(2 * np.pi * np.cumsum(4 + 18 * k ** 2) / SR)
    x += filt(s, 300 + 5200 * k ** 2, 1.1) * trem * .5
    return fade(x * k ** pw, .01, .004)


def whoosh(dur=.7, peak=.5, f0=300, f1=4200, q=1.1, p0=-.7, p1=.7):
    n = int(dur * SR)
    k = tt(n) / dur
    b = np.where(k < peak, (k / peak) ** 2.2, ((1 - k) / (1 - peak)) ** 1.6)
    x = filt(noise(n), f0 + (f1 - f0) * b, q, "bp") * b
    x += filt(noise(n), 180 + 300 * b, .8, "lp") * b * .5
    a = (p0 + (p1 - p0) * k + 1) * np.pi / 4
    return fade(np.stack([x * np.cos(a), x * np.sin(a)]) * 1.5, .004, .02)


def revcym(dur=1.2):
    return crash(dur * .55)[:, :int(dur * SR)][:, ::-1] * np.linspace(0, 1, int(dur * SR)) ** 1.5


def zap(f0=5200, f1=700, d=.09):
    n = int(.32 * SR)
    t = tt(n)
    f = f1 + (f0 - f1) * np.exp(-t / .028)
    return fade(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / d) * .7, .0008, .05)


# ------------------------------------------------------------ kompozisyon (re minor)
D1, D2, D3, D4, D5 = 26, 38, 50, 62, 74
CH = {"Dm": (50, 57, 62, 65), "Bb": (46, 53, 58, 62, 65), "F": (41, 53, 57, 60, 65), "C": (48, 55, 60, 64), "Gm": (43, 55, 58, 62), "A": (45, 57, 61, 64)}
kicks = []


def K(t, g=1.0, **k):
    kicks.append((t, g))
    low.add(kick(**k), t, .92 * g)


def hit(t, g=1.0, big=True):
    """Buyuk darbe"""
    low.add(boom(105, 32, 1.35 if big else .6), t, .95 * g)
    fx.add(crash(1.5 if big else .7), t, .26 * g)
    verb.add(crash(.7), t, .10 * g)
    m = metal(rng.uniform(240, 340), .8)
    fx.add(m, t, .16 * g)
    verb.add(m, t, .22 * g)
    kicks.append((t, 1.15 * g))


# --- 0-8 sn: karanlik
n = int(8.0 * SR)
t = tt(n)
dr = (sine(mtof(D1), n) * .55 + filt(saw(mtof(D1) * 1.003, n) + saw(mtof(D2) * .998, n), 130 + 90 * np.sin(2 * np.pi * .11 * t) + 260 * (t / 8) ** 2, 1.4) * .30)
dr *= np.minimum(1, t / 1.6) * np.where(t > 7.42, np.clip((7.5 - t) / .08, 0, 1), 1)
bass.add(dr, 0, .62)
wind = np.stack([filt(noise(n), 420 + 260 * np.sin(2 * np.pi * (.13 + .03 * i) * t + i), 1.4, "bp") for i in range(2)]) * np.minimum(1, t / 2) * np.where(t > 7.42, np.clip((7.5 - t) / .08, 0, 1), 1)
fx.add(wind, 0, .055)
for tq, g in ((0.0, .55), (2.0, .70), (4.0, .85)):
    low.add(boom(80, 33, 1.1, 1.3), tq, .62 * g)
    b = brass((D1, D2, D2 + 7), 1.3, 700, .16, 1.3, .9)
    synth.add(b, tq, .22 * g)
    verb.add(b, tq, .30 * g)
for q in np.arange(1.0, 7.4, 1.0):                                   # kalp atisi
    low.add(filt(kick(44, .16, 1.4, 0), 220, .7), q, .42)
    low.add(filt(kick(44, .13, 1.4, 0), 200, .7), q + .23, .28)
for tq, p0, p1, d in ((.10, -.9, .8, 1.75), (2.10, .9, -.7, 1.7), (4.95, .9, -.1, 2.3)):  # isik cizgileri
    w = whoosh(d, .55, 700, 5200, 2.6, p0, p1)
    fx.add(w, tq, .20)
    verb.add(w, tq, .26)
for i, m in enumerate((74, 77, 81, 86)):                             # LEGION yazisi parlar
    s = bell(m, 1.1)
    synth.add(s, 5.9 + i * .125, .085, -.4 + i * .27)
    verb.add(s, 5.9 + i * .125, .16, -.4 + i * .27)
k = 0
for q in np.arange(4.0, 7.45, .125):                                 # saat tikirtisi
    a = (q - 4) / 3.5
    if q < 5.5 and k % 2:
        k += 1
        continue
    drums.add(hat(.014 + .012 * a, 6500), q, .05 + .20 * a ** 1.5, .5 * (-1) ** k)
    k += 1
rs = riser(3.5, 180, 8200, (38, 62), 2.6)
fx.add(rs, 4.0, .34)
verb.add(rs, 4.0, .10)
fx.add(revcym(1.4), 6.1, .30)

# --- 8 sn: DARBE. kapak acilir
hit(8.0, 1.12)
b = brass((D1, D2, D2 + 7, D3), 2.6, 3400, .04, 2.4, 1.2)
synth.add(b, 8.0, .46)
verb.add(b, 8.0, .40)
fx.add(whoosh(1.1, .28, 200, 3400, .9, -.3, .5), 8.0, .34)
n = int(1.15 * SR)                                                   # klavye tutusur: elektrik yukselisi
k_ = tt(n) / 1.15
up = filt(saw(mtof(45 + 36 * k_ ** .7), n) + saw(mtof(45.1 + 36 * k_ ** .7), n), 500 + 6000 * k_, 2.2) * np.sin(np.pi * k_) ** .8
fx.add(up, 8.11, .070)
verb.add(up, 8.11, .10)
for i in range(26):
    q = 8.15 + i * .041 + rng.uniform(-.01, .01)
    s = bell(rng.choice((74, 77, 81, 84, 86, 89, 93)), .16)
    synth.add(s, q, .034, rng.uniform(-.9, .9))
    verb.add(s, q, .050, rng.uniform(-.9, .9))

# --- ritim: 8-26 ve 32-36
ARP = (62, 69, 74, 77, 74, 69, 65, 69)


def bar_bass(t0, root, pat, cut=1500, g=.50, drive=3.0):
    for st, ln, o, c in pat:
        if root in (22, 24):
            o = {3: 7, -2: -5 if root == 22 else -2}.get(o, o)
        s = growl(root + o, ln * .125 * .92, cut * c, .10 + .03 * ln, drive)
        bass.add(s, t0 + st * .125, g)


P1 = ((0, 2, 0, 1.2), (3, 2, 0, .8), (6, 1, 12, 1.4), (7, 1, 0, .7), (8, 2, 0, 1.1), (11, 1, 0, .9), (12, 1, 12, 1.5), (14, 2, 3, 1.0))
P2 = ((0, 2, 0, 1.2), (3, 1, 0, .9), (4, 1, 12, 1.5), (6, 2, 0, .9), (9, 1, 0, .8), (10, 1, 12, 1.4), (12, 2, -2, 1.1), (14, 1, 0, .8), (15, 1, 12, 1.6))


def groove(t0, root, pat, full=True, snr=True):
    for q, g in ((0, 1), (.75, .72), (1.25, .60)) if not full else ((0, 1), (.375, .55), (.75, .75), (1.25, .8), (1.625, .5)):
        K(t0 + q, g)
    if snr:
        for q in (1.0,) if not full else (.5, 1.5):
            s = snare()
            drums.add(s, t0 + q, .56)
            drums.add(clap(), t0 + q, .42)
            verb.add(s, t0 + q, .13)
    for i in range(16):
        drums.add(hat(.020 if i % 4 else .034), t0 + i * .125, (.15 if i % 2 else .22) * (1.15 if i % 4 == 2 else 1), .35 * (-1) ** i)
    drums.add(hat(.13, 6500), t0 + .25, .13, .2)
    drums.add(hat(.13, 6500), t0 + 1.25, .13, -.2)
    bar_bass(t0, root, pat)


def arp(t0, bars, notes, g=.12, cut=3600, rise=0.0):
    k = 0
    for q in np.arange(0, bars * 2 - 1e-6, .125):
        m = notes[k % len(notes)]
        s = pluck(m, .42, cut * (1 + rise * q / (bars * 2)), .085)
        p = .55 * np.sin(k * .9)
        synth.add(s, t0 + q, g * (1.15 if k % 4 == 0 else .85), p)
        dly.add(s, t0 + q, g * .42, -p)
        k += 1


groove(8.0, D1, ((8, 3, 0, 1.1), (12, 1, 12, 1.4), (14, 2, 0, 1.0)), full=False, snr=False)
for i, m in enumerate((62, 65, 69, 74, 77, 81, 86)):                 # L E G I O N 5
    q = 10.0 + i * .125
    s = pluck(m, .5, 6000, .13)
    synth.add(s, q, .26, -.7 + i * .23)
    dly.add(s, q, .16, .7 - i * .23)
    drums.add(filt(snare(.05), 900, .7, "hp"), q, .16 + .03 * i)
    verb.add(bell(m + 12, .4), q, .10)
hit(10.0, .55, False)
groove(10.0, 22, P1, full=False)
hit(10.875, .70, False)
fx.add(revcym(.9), 11.1, .26)

# 12: parcalara ayrilma
hit(12.0, .85)
fx.add(whoosh(1.2, .22, 260, 5200, 1.0, -.6, .6), 12.05, .46)
for q, f in ((12.12, 1), (12.20, 1.18), (12.29, .86), (12.40, 1.32)):
    s = click((980 * f, 1890 * f, 3100 * f), .03, 110)
    fx.add(s, q, .30, rng.uniform(-.5, .5))
    verb.add(s, q, .20)
groove(12.0, D1, P2, full=True)
arp(12.0, 1, ARP, .10, 2600, .6)
fx.add(revcym(.8), 13.2, .24)

# 14: i9 - 24 cekirdek tik tik yanar
hit(14.0, .60, False)
sc = (50, 53, 55, 57, 60, 62, 65, 67, 69, 72, 74, 77)
for i in range(24):
    q = 14.02 + i / 12
    m = sc[i % 12] + 12 * (i // 12)
    s = pluck(m, .3, 5200, .06)
    synth.add(s, q, .155 + .004 * i, -.6 + 1.2 * (i % 8) / 7)
    dly.add(s, q, .06, .3)
    drums.add(click((1700 + i * 60, 3100 + i * 70, 5200), .006, 200), q, .11)
groove(14.0, D1, P1, full=False)
fx.add(riser(2.0, 300, 9000, (50, 69), 2.2), 14.0, .22)
hit(16.0, 1.0)
b = brass((D1, D2, D2 + 7), 1.1, 2600, .03, 2.2, .6)
synth.add(b, 16.0, .30)
groove(16.0, D1, P2)
arp(16.0, 1, ARP, .12, 3400, .4)
fx.add(revcym(.7), 17.3, .24)

# 18: RTX 5070 - isinlar
hit(18.0, .72, False)
for i in range(6):
    s = zap(6200 - i * 420, 620 + i * 90)
    fx.add(s, 18.24 + i * .04, .13, -.8 + i * .32)
    verb.add(s, 18.24 + i * .04, .16, .8 - i * .32)
groove(18.0, 22, P1)
arp(18.0, 1, tuple(m if m not in (69,) else 70 for m in ARP), .12, 3600, .4)
hit(20.0, .95)
b = brass((22, 34, 41), 1.0, 2600, .03, 2.2, .6)
synth.add(b, 20.0, .28)
groove(20.0, 24, P2)
arp(20.0, 1, (60, 67, 72, 76, 72, 67, 64, 67), .12, 4000, .4)
for i, m in enumerate((72, 76, 79, 84)):                             # 4 x GDDR7
    s = bell(m, .45)
    synth.add(s, 20.0 + i * .25, .20, -.5 + i * .33)
    verb.add(s, 20.0 + i * .25, .18)
fx.add(whoosh(.5, .8, 500, 6000, 1.2, .7, -.6), 21.55, .34)

# 22: RAM
hit(22.0, .50, False)
groove(22.0, D1, P1)
for q, f in ((22.5, 1.0), (23.0, 1.16)):
    fx.add(whoosh(.34, .86, 300, 3600, 1.1, .5, 0), q - .30, .36)
    s = click((1150 * f, 2250 * f, 3700 * f), .022, 118)
    fx.add(s, q, .85)
    verb.add(s, q, .34)
    low.add(boom(120, 42, .32), q, .55)
    s = bell(69 if f == 1 else 74, .5)
    synth.add(s, q, .15)
    verb.add(s, q, .18)
arp(23.0, .5, (62, 65, 69, 74), .11, 3600)

# 24: SSD
groove(24.0, 22, P2)
fx.add(whoosh(.40, .86, 300, 4200, 1.1, -.6, .2), 24.14, .40)
s = click((1320, 2600, 4150), .02, 130)
fx.add(s, 24.5, .85)
verb.add(s, 24.5, .34)
low.add(boom(120, 42, .4), 24.5, .55)
n = int(1.5 * SR)                                                    # veri akisi
k_ = tt(n) / 1.5
ds = np.stack([filt(noise(n), 1500 + 5200 * k_ ** 1.4, 2.4, "bp") * (.55 + .45 * np.sign(sine(24 + 26 * k_, n, i * .5))) for i in range(2)]) * k_ ** 1.1
fx.add(fade(ds, .02, .01), 24.5, .24)
arp(24.5, .75, (65, 70, 74, 77, 82, 77), .12, 4200, .8)
fx.add(riser(1.5, 400, 9500, (46, 70), 2.0), 24.5, .22)

# --- 26-30 sn: sessizlik, gunes dogar (OLED)
low.add(boom(70, 28, 2.4, 1.2), 26.0, .80)
verb.add(boom(120, 40, .4), 26.0, .12)
for t0, ch, d in ((26.42, "Dm", 1.6), (28.0, "Bb", 1.05), (29.0, "C", 1.0)):
    p = pad(CH[ch], d, 380 if t0 < 27 else 1100, 2300 if t0 < 27 else 2600, 1.15 if t0 < 27 else .10, .55)
    synth.add(p, t0, .30)
    verb.add(p, t0, .26)
    n = int((d + .3) * SR)
    bass.add(fade(np.tanh(sine(mtof({"Dm": D1, "Bb": 22, "C": 24}[ch]), n) * 1.6) * np.minimum(1, tt(n) / .5), .02, .25), t0, .40)
b = brass((D3, D3 + 7, D4), 1.9, 2100, 1.1, 1.0, 1.0)
synth.add(b, 26.5, .20)
verb.add(b, 26.5, .26)
for i, m in enumerate((69, 74, 77, 81, 74, 77, 82, 86)):
    s = bell(m, 1.0)
    synth.add(s, 27.0 + i * .25, .068, -.6 + (i * .37) % 1.2)
    verb.add(s, 27.0 + i * .25, .13)
    dly.add(s, 27.0 + i * .25, .05)
fx.add(riser(1.1, 300, 9500, (50, 74), 2.0), 28.9, .30)
fx.add(whoosh(1.0, .86, 240, 5200, .9, -.2, .2), 29.0, .42)

# --- 30-32 sn: 165 Hz
hit(30.0, .75, False)
bass.add(growl(D1, 1.95, 1700, .1, 3.0, wob=8), 30.0, .42)
for i in range(4):
    K(30.0 + i * .5, .85)
k = 0
tq = 30.0
while tq < 31.93:                                                    # hizlanan rulo
    a = (tq - 30) / 2
    drums.add(hat(.012, 7500 + 1500 * a), tq, .10 + .12 * a, .6 * np.sin(k))
    s = pluck((62, 69, 74, 81)[k % 4] + (12 if a > .5 else 0), .16, 3000 + 5000 * a, .04)
    synth.add(s, tq, .10 + .05 * a, .6 * np.sin(k * 1.7))
    tq += .125 if a < .25 else (.0625 if a < .75 else .03125)
    k += 1
fx.add(riser(2.0, 250, 10000, (50, 74), 2.0), 30.0, .30)
for i in range(8):
    drums.add(snare(.07), 31.0 + i * .125, .14 + .045 * i)

# --- 32-36 sn: hizli kesmeler
for b_, (root, pat) in enumerate(((D1, P2), (22, P1))):
    t0 = 32.0 + b_ * 2
    for i in range(4):
        K(t0 + i * .5, 1.0)
    K(t0 + 1.75, .6)
    for q in (.5, 1.5):
        s = snare(.17)
        drums.add(s, t0 + q, .60)
        drums.add(clap(), t0 + q, .46)
        verb.add(s, t0 + q, .14)
    for i in range(16):
        drums.add(hat(.020 if i % 2 else .03), t0 + i * .125, .20 if i % 2 else .14, .4 * (-1) ** i)
    for i in range(4):
        drums.add(hat(.11, 6500), t0 + .25 + i * .5, .20, .15 * (-1) ** i)
    bar_bass(t0, root, pat, 1900, .52, 3.4)
arp(32.0, 1, ARP, .15, 4600)
arp(34.0, 1, (62, 65, 70, 77, 74, 70, 65, 70), .16, 5200)
p = pad((62, 65, 69), 2.0, 2200, 2600, .02, .2)
synth.add(p, 32.0, .13)
p = pad((58, 62, 65, 70), 2.0, 2600, 3400, .02, .1)
synth.add(p, 34.0, .14)
for i in range(8):                                                   # kesme vuruslari
    q = 32.0 + i * .5
    m = metal(rng.uniform(280, 520), .35, 7)
    fx.add(m, q, .13)
    fx.add(whoosh(.26, .9, 500, 5200, 1.1, (-1) ** i * .7, 0), q - .23, .30)
hit(32.0, .85, False)
hit(34.0, .65, False)
fx.add(click((1500, 2900, 4600), .012, 170), 32.10, .55)             # W tusu
fx.add(click((2600, 4100, 6100), .010, 260), 34.05, .36)             # deklansor
fx.add(click((2300, 3800, 5600), .012, 240), 34.12, .32)
for i in range(8):
    drums.add(snare(.08), 35.5 + i * .0625, .16 + .05 * i)
fx.add(riser(1.5, 400, 10000, (50, 74), 2.0), 34.5, .26)
fx.add(revcym(1.0), 35.0, .30)

# --- 36-44 sn: final
hit(36.0, 1.15)
for t0, ch, root, d in ((36.0, "Dm", D1, 2.0), (38.0, "Bb", 22, 2.0), (40.0, "C", 24, 1.0), (41.0, "A", 21, 1.0), (42.0, "Dm", D1, 1.4)):
    last = t0 == 42.0
    p = pad(CH[ch] + ((74,) if last else ()), d, 1500, 2600, .03, .5 if not last else 1.2)
    synth.add(p, t0, .30)
    verb.add(p, t0, .20)
    b = brass((root, root + 12, root + 19, root + 24), d * .9, 2700 if t0 in (36., 42.) else 1900, .04, 1.9, .5 if not last else 1.4)
    synth.add(b, t0, .34 if t0 in (36., 42.) else .22)
    verb.add(b, t0, .24)
    n = int(d * .98 * SR)
    bass.add(fade(np.tanh(sine(mtof(root), n) * 1.8) * .9, .01, .12), t0, .42)
for t0, root in ((36.0, D1), (38.0, 22), (40.0, 24)):
    for q, g in ((0, 1), (.75, .7), (1.25, .6)):
        K(t0 + q, g)
    s = snare(.24)
    drums.add(s, t0 + 1.0, .62)
    drums.add(clap(), t0 + 1.0, .42)
    verb.add(s, t0 + 1.0, .24)
    for i in range(16):
        drums.add(hat(.018 if i % 4 else .03), t0 + i * .125, .11 if i % 2 else .16, .35 * (-1) ** i)
arp(36.0, 1, ARP, .13, 4200)
arp(38.0, 1, (62, 65, 70, 77, 74, 70, 65, 70), .13, 4400)
arp(40.0, .5, (60, 64, 67, 72), .13, 4600)
arp(41.0, .5, (61, 64, 69, 73), .14, 5000)
for q, m in ((36.0, 74), (36.75, 77), (37.0, 81), (38.0, 82), (38.75, 81), (39.0, 77), (40.0, 79), (40.5, 76), (41.0, 73), (41.5, 76), (42.0, 74)):  # ana ezgi
    s = bell(m, .9) * .7 + np.pad(pluck(m, .9, 3800, .22), (0, max(0, len(bell(m, .9)) - int(.9 * SR))))[:len(bell(m, .9))] * .7
    synth.add(s, q, .20)
    verb.add(s, q, .18)
    dly.add(s, q, .07)
fx.add(riser(1.0, 400, 8000, (57, 69), 2.0), 41.0, .20)
fx.add(revcym(.9), 41.1, .28)
hit(42.0, 1.15)
for i, m in enumerate((74, 81, 86, 93)):
    s = bell(m, 1.4)
    verb.add(s, 42.0 + i * .06, .12)


# ------------------------------------------------------------ miks
def make_ir(rt=2.6, pre=.018, seed=1):
    r = np.random.default_rng(seed)
    n = int(rt * 1.25 * SR)
    t = tt(n)
    out = []
    for _ in range(2):
        x = np.zeros(n)
        for lo, hi, k in ((150, 500, .9), (500, 2000, 1.0), (2000, 5500, .72), (5500, 11000, .42)):
            sos = signal.butter(2, (lo, hi), "band", fs=SR, output="sos")
            x += signal.sosfilt(sos, r.standard_normal(n)) * 10 ** (-3 * t / (rt * k))
        x *= np.minimum(1, t / .012)
        out.append(np.concatenate([np.zeros(int(pre * SR)), x]))
    ir = np.stack(out)
    return ir / np.sqrt((ir ** 2).sum(1, keepdims=True))


L_ = drums.x.shape[1]
rv = signal.fftconvolve(verb.x, make_ir(), axes=1)[:, :L_]
# ping-pong gecikme (noktali sekizlik)
d = int(.375 * SR)
dl = np.zeros_like(dly.x)
src = dly.x
g_ = 1.0
for i in range(1, 7):
    g_ *= .52
    s = src[::-1] if i % 2 else src
    dl[:, d * i:] += filt(s, 5200 * .82 ** i, .7)[:, :-d * i] * g_

# yan zincir: vuruslarda bas ve sentez kisilir
sc_ = np.ones(L_)
for tq, g in kicks:
    i = int(tq * SR)
    m = int(.30 * SR)
    e = 1 - min(.80, .72 * g) * np.exp(-tt(m) / .085)
    j = min(L_, i + m)
    if j > i:
        sc_[i:j] = np.minimum(sc_[i:j], e[:j - i])
sc_ = signal.sosfiltfilt(signal.butter(1, 90, fs=SR, output="sos"), sc_)
hp = lambda x, f: signal.sosfilt(signal.butter(2, f, "hp", fs=SR, output="sos"), x, axis=1)


def shelf(x, f, db, hi=True):
    y = signal.sosfilt(signal.butter(1, f, "hp" if hi else "lp", fs=SR, output="sos"), x, axis=1)
    return x + y * (10 ** (db / 20) - 1)


bs = bass.x * sc_
m_ = bs.mean(0)
bs = np.stack([m_, m_]) * .75 + bs * .25 + hp((bs - m_) * .5, 200)      # alt frekanslar mono
m_ = low.x.mean(0)
lw = np.stack([m_, m_])
lw = np.tanh(lw * 1.5) / 1.5 * .55 + hp(np.tanh(lw * 3.0), 130) * .16     # ust harmonikler: laptop hoparlorunde de duyulsun
mix = (lw + drums.x * 1.35 + bs * .80 + hp(synth.x, 95) * (.42 + .58 * sc_) * 2.35 + hp(fx.x, 70) * 1.55
       + hp(rv, 190) * (.45 + .55 * sc_) * 1.35 + hp(dl, 260) * 1.75)
mix = hp(mix, 30)
mix = shelf(mix, 5200, 2.0)
mix = mix[:, :N]


@njit(cache=True)
def comp(x, thr, ratio, att, rel, sr):
    n = x.shape[1]
    e = 0.0
    a, r = np.exp(-1 / (att * sr)), np.exp(-1 / (rel * sr))
    g = np.empty(n)
    for i in range(n):
        p = max(abs(x[0, i]), abs(x[1, i]))
        e = a * e + (1 - a) * p if p > e else r * e + (1 - r) * p
        g[i] = 1.0 if e <= thr else (thr * (e / thr) ** (1 / ratio)) / e
    return g


mix /= np.percentile(np.abs(mix), 99.9)
mix *= comp(mix, .50, 1.9, .015, .18, SR)
mix /= np.percentile(np.abs(mix), 99.95)
mix = np.tanh(mix * .92) / np.tanh(.92) * .80                              # yumusak doyma
T_ = tt(N)
db = np.interp(T_, (0, 2, 4, 6.4, 7.40, 7.50, 7.60, 7.995, 8.0, 25.95, 26.5, 28.9, 30.0, 35.4, 36.0, DUR),
               (-11, -9.5, -8, -5.5, -3.5, -9, -26, -34, 1.0, 0, -5, -2, 0, .3, 1.0, .4))
mix *= 10 ** (db / 20)
# 7,83: sessizlikte guc tusu
n = int(.5 * SR)
t = tt(n)
bl = (np.sin(2 * np.pi * 1174.7 * t) * np.exp(-t / .055) + .5 * np.sin(2 * np.pi * 2349.3 * t) * np.exp(-t / .035)) * np.minimum(1, t / .002) * .10
bl[:int(.03 * SR)] += filt(noise(int(.03 * SR)), 3400, 1.0, "bp") * np.exp(-tt(int(.03 * SR)) / .003) * .10
i = int(235 / 30 * SR)
mix[:, i:i + n] += fade(bl, .0005, .1)
# ileri bakisli sinirlayici
pk = np.abs(signal.resample_poly(mix, 2, 1, axis=1)).max(0)
pk = np.maximum(pk[::2], pk[1::2])[:N]
la = int(.004 * SR)
from scipy.ndimage import maximum_filter1d, uniform_filter1d  # noqa: E402
g = np.minimum(1, .80 / np.maximum(maximum_filter1d(pk, 2 * la + 1), 1e-9))
g = uniform_filter1d(g, la * 2 + 1)
mix = mix * g * 1.0
e = np.ones(N)
f = int(1.1 * SR)
e[-f:] = np.linspace(1, 0, f) ** 1.6
mix *= e
out = sys.argv[1] if len(sys.argv) > 1 else "muzik.wav"
wavfile.write(out, SR, (np.clip(mix.T, -1, 1) * 32767).astype(np.int16))
print("yazildi", out, "tepe", round(float(np.abs(mix).max()), 3), "rms", round(float(np.sqrt((mix ** 2).mean())), 3))
