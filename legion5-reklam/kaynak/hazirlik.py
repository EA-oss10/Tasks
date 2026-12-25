"""Kurgunun ihtiyac duydugu iki dosyayi uretir:
  legion5.png     : 3D sahnedeki harflerin aynisi, duz maske olarak
  cekimler.json   : her cekimin suresi ve render edilen kare listesi

python hazirlik.py CIKTI_KLASORU
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import model as A  # noqa: E402
import shots  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
J = {}
for k, v in shots.SHOTS.items():
    f = sorted(set(v["seq"])) if v["seq"] else sorted({*range(0, v["n"], v["step"]), v["n"] - 1})
    J[k] = dict(sure=v["dur"], n=v["n"], kareler=f, w=v["w"], h=v["h"])
json.dump(J, open(os.path.join(out, "cekimler.json"), "w"))

B = A.legion_logo_data(100, 4)
polys = [[B.v[i][:2] for i in f] for f in B.f if len(f) >= 3 and all(abs(B.v[i][2] - 4) < 1e-6 for i in f)]
x0 = min(p[0] for q in polys for p in q)
polys = [[(a - x0, b + 50) for a, b in q] for q in polys]             # logo verisi merkeze gore tanimli
t, w, H = 21.5, 104, 100
x5 = max(p[0] for q in polys for p in q) + 76
five = [(0, 0), (w - 13, 0), (w, 13), (w, 48), (w - 13, 61), (t, 61), (t, H - t), (w - 3, H - t), (w - 3, H), (0, H), (0, 61 - t),
        (w - t - 4, 61 - t), (w - t, 57 - t), (w - t, t + 4), (w - t - 4, t), (0, t)]
polys.append([(x5 + a, b) for a, b in five])
S = 4
W = int((x5 + w + 4) * S)
im = np.zeros((int((H + 14) * S), W), np.uint8)
for q in polys:
    pts = np.array([((a + 2) * S, (H + 7 - b) * S) for a, b in q])
    one = np.zeros_like(im)
    cv2.fillPoly(one, [np.round(pts * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    im = np.maximum(im, one)
cv2.imwrite(os.path.join(out, "legion5.png"), im)
print("tamam", im.shape, {k: len(v["kareler"]) for k, v in J.items()})
