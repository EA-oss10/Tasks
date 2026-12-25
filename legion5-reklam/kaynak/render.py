"""Cekim render edici.

python render.py CEKIM CIKTI_KLASORU [--olcek 1.0] [--spp N] [--adim N] [--parca i/n] [--kareler a,b,c] [--iplik N]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402

import shots  # noqa: E402
import studio  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cekim")
ap.add_argument("cikti")
ap.add_argument("--olcek", type=float, default=1.0)
ap.add_argument("--spp", type=int, default=0)
ap.add_argument("--adim", type=int, default=0)
ap.add_argument("--parca", default="0/1")
ap.add_argument("--kareler", default="")
ap.add_argument("--iplik", type=int, default=0)
ap.add_argument("--png", action="store_true")
a = ap.parse_args()

S = shots.SHOTS[a.cekim]
studio.reset()
sc = studio.setup(round(S["w"] * a.olcek), round(S["h"] * a.olcek), a.spp or S["spp"], threads=a.iplik)
sc.cycles.use_light_tree = False
sc.cycles.denoising_quality = "BALANCED"
sc.render.fps = shots.FPS
if a.png:
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
upd, anim = S["fn"]()

if S["blur"]:
    for f in range(-1, S["n"] + 2):
        upd(f / shots.FPS)
        for ob in anim:
            for ch in ("location", "rotation_euler", "scale"):
                ob.keyframe_insert(ch, frame=f)
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 0.5

step = a.adim or S["step"]
if a.kareler:
    frames = [int(q) for q in a.kareler.split(",")]
elif S["seq"] and not a.adim:
    frames = sorted(set(S["seq"]))
else:
    frames = list(range(0, S["n"], step))
    if frames[-1] != S["n"] - 1:
        frames.append(S["n"] - 1)
i, n = (int(q) for q in a.parca.split("/"))
os.makedirs(a.cikti, exist_ok=True)
ext = "png" if a.png else "exr"
for f in frames[i::n]:
    p = os.path.join(os.path.abspath(a.cikti), f"{f:04d}.{ext}")
    if os.path.exists(p) and os.path.getsize(p) > 0:
        continue
    t0 = time.time()
    sc.frame_set(f)
    upd(f / shots.FPS)
    tmp = p[:-4] + f"_tmp{os.getpid()}.{ext}"
    studio.render(tmp)
    os.replace(tmp, p)
    print(f"KARE {a.cekim} {f} {time.time() - t0:.1f}s", flush=True)
print("BITTI", a.cekim, a.parca, flush=True)
