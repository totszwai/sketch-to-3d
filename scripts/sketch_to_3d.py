#!/usr/bin/env python3
"""sketch-to-3d: drawn turnaround views -> textured GLB, scores.json and one compare.png.

  python sketch_to_3d.py settings.toml [--quick] [--out DIR] [--bench body.glb]

Conventions (see README): world Y up, metres, the character faces +Z, +X is the character's LEFT.
A view's yaw is how far the camera has orbited from the front toward the character's left
(0 front, 90 her left side, 180 back, 270 her right side); pitch > 0 is a camera above looking down.
All cameras are orthographic, drawn at the same scale.
"""
import argparse, hashlib, json, os, sys, tomllib, warnings
from pathlib import Path
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error"); os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore")
import numpy as np, cv2, trimesh
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

DEFAULTS = dict(height_m=1.65, voxel_mm=3.0, depth_model="depth-anything/Depth-Anything-V2-Small-hf",
                mask_model="isnet-general-use", target_faces=160000, texture_size=4096, refine_iters=2,
                trunc_mm=20.0, carve_votes=2, min_iou=0.85, face_relief=True, out="out")
QUICK = dict(voxel_mm=8.0, target_faces=30000, texture_size=1024, refine_iters=1)
np.seterr(all="ignore")
_models = {}

# ---------------------------------------------------------------- inputs (cached masks + depth)
def model(kind, name):
    if (kind, name) not in _models:
        if kind == "mask":
            from rembg import new_session
            _models[kind, name] = new_session(name)
        else:
            import torch
            from transformers import pipeline
            torch.set_num_threads(os.cpu_count() or 4)
            _models[kind, name] = pipeline("depth-estimation", model=name, device="cpu")
    return _models[kind, name]

def cached(cache, im, kind, name, fn):
    key = hashlib.sha1(im.tobytes() + f"{im.size}{kind}:{name}".encode()).hexdigest()[:20]
    f = cache / f"{kind}-{key}.npy"
    if f.exists(): return np.load(f)
    a = fn(); np.save(f, a); return a

def mask_of(im, S, cache):
    from rembg import remove
    return cached(cache, im, "mask", S["mask_model"],
                  lambda: np.array(remove(im, session=model("mask", S["mask_model"]), only_mask=True)) > 127)

def depth_of(im, S, cache, kind="depth"):
    def run():
        d = model("depth", S["depth_model"])(im)["predicted_depth"]
        d = np.asarray(d.squeeze().float().numpy(), np.float32)
        return np.array(Image.fromarray(d).resize(im.size, Image.BILINEAR))
    return cached(cache, im, kind, S["depth_model"], run)

def clean(m):
    lab, n = ndi.label(m)
    if n == 0: sys.exit("empty mask: is the character on a plain background?")
    sz = ndi.sum(m, lab, range(1, n + 1))
    return ndi.binary_opening(np.r_[False, sz > 0.01 * sz.max()][lab], iterations=1)

def frame(m):  # feet row, centre column, height in px
    rows = np.where(m.any(1))[0]; top, bot = rows[0], rows[-1]
    cols = np.where(m[top:top + int(0.05 * (bot - top)) + 1].any(0))[0]  # crown of the head sits on the vertical axis from any yaw
    return float(bot), (cols[0] + cols[-1]) / 2, float(bot - top)

def cam(yaw, pitch):  # image right, image up, unit vector toward the camera
    t, p = np.radians(yaw), np.radians(pitch)
    c = np.array([np.sin(t) * np.cos(p), np.sin(p), np.cos(t) * np.cos(p)])
    r = np.cross(-c, [0, 1, 0]); r /= np.linalg.norm(r)
    return r, np.cross(r, -c), c

def load_views(S, base, cache):
    V = []
    for c in S["view"]:
        geo = Image.open(base / c["image"]).convert("RGB")
        tex = Image.open(base / c["texture"]).convert("RGB") if c.get("texture") else geo
        m = clean(mask_of(geo, S, cache)); d = depth_of(geo, S, cache)
        lo, hi = np.percentile(d[m], [1, 99]); d = (d - lo) / (hi - lo + 1e-9)
        bot, cen, hpx = frame(m)
        mt = m if tex is geo else clean(mask_of(tex, S, cache))
        r, u, cv = cam(c.get("yaw", 0), c.get("pitch", 0))
        V.append(dict(name=c.get("name", Path(c["image"]).stem), yaw=float(c.get("yaw", 0)) % 360,
                      pitch=float(c.get("pitch", 0)), geo=geo, tex=np.asarray(tex, np.float32), m=m, d=d, mt=mt,
                      bot=bot, cen=cen, hpx=hpx, tframe=frame(mt), r=r, u=u, c=cv, dr=0.0, dc=0.0))
    flat = [v["hpx"] for v in V if abs(v["pitch"]) < 1] or [v["hpx"] for v in V]
    return V, S["height_m"] / float(np.median(flat))

# ---------------------------------------------------------------- rig: shared voxel volume + one grid per view
class Rig:
    def __init__(s, V, px, H, vox):
        s.V, s.px, s.H, s.vox = V, px, H, vox
        s.R = max(np.abs(np.where(v["m"].any(0))[0][[0, -1]] - v["cen"]).max() for v in V) * px + 0.04
        n = int(np.ceil(2 * s.R / vox)); s.xs = (np.arange(n) - (n - 1) / 2) * vox
        s.ys = np.arange(-0.02, H + 0.03, vox); s.Ug = s.xs.copy()
        s.Vg = np.arange(-s.R, H + s.R, vox); s.nv, s.nu = len(s.Vg), len(s.Ug)
        X, Z = np.meshgrid(s.xs, s.xs, indexing="ij")
        for v in V:
            iu = np.rint((X * v["r"][0] + Z * v["r"][2] - s.Ug[0]) / vox).astype(np.int32)
            v["oku"] = (iu >= 0) & (iu < s.nu); v["iu"] = np.clip(iu, 0, s.nu - 1)
            v["Vxz"] = X * v["u"][0] + Z * v["u"][2]; v["gxz"] = X * v["c"][0] + Z * v["c"][2]
        s.regrid()

    def sample(s, v, arr, order, U=None):  # image -> view grid
        row = v["bot"] - s.Vg[:, None] / s.px + v["dr"]
        col = v["cen"] + (s.Ug[None, :] if U is None else U) / s.px + v["dc"]
        row, col = np.broadcast_arrays(row, col)
        return ndi.map_coordinates(arr.astype(np.float32), [row, col], order=order, cval=0)

    def regrid(s):
        for v in s.V:
            v["gm"] = s.sample(v, v["m"], 1) > 0.5; v["gd"] = s.sample(v, v["d"], 1)
            v["Umap"] = np.tile(s.Ug, (s.nv, 1))

    def slab(s, v, iy):
        iv = np.rint((v["Vxz"] + s.ys[iy] * v["u"][1] - s.Vg[0]) / s.vox).astype(np.int32)
        ok = v["oku"] & (iv >= 0) & (iv < s.nv)
        return np.clip(iv, 0, s.nv - 1), v["iu"], ok, v["gxz"] + s.ys[iy] * v["c"][1]

    def hulls(s, act):  # visual hull of act views, and each view's projection of the hull carved by the OTHER act views
        hull = np.zeros((len(s.ys), s.nu, s.nu), bool); P = [np.zeros((s.nv, s.nu), bool) for _ in s.V]
        for iy in range(len(s.ys)):
            ins = []
            for v in s.V:
                iv, iu, ok, _ = s.slab(v, iy); ins.append((v["gm"][iv, iu] & ok, iv, iu))
            cnt = sum(ins[k][0].astype(np.int8) for k in act); hull[iy] = cnt == len(act)
            for k, (a, iv, iu) in enumerate(ins):
                loo = (cnt - a * (k in act)) == len(act) - (k in act)
                P[k][iv[loo], iu[loo]] = True
        return hull, [ndi.binary_closing(p) for p in P]

    def project(s, occ, v):  # front-most height per grid cell (-inf where empty)
        zb = np.full((s.nv, s.nu), -np.inf)
        for iy in range(len(s.ys)):
            iv, iu, ok, g = s.slab(v, iy); sel = occ[iy] & ok
            np.maximum.at(zb, (iv[sel], iu[sel]), g[sel])
        return zb

    def fuse(s, act, Hs, Ws, TR, hull, S):  # truncated signed-distance fusion of every view's depth surface
        F = np.empty(hull.shape, np.float32)
        for iy in range(len(s.ys)):
            num = np.zeros(hull.shape[1:]); den = np.zeros_like(num)
            empty = np.zeros(num.shape, np.int8); inside = np.ones(num.shape, bool)
            for k in act:
                iv, iu, ok, g = s.slab(s.V[k], iy)
                sd = np.where(ok, Hs[k][iv, iu], np.nan) - g; w = Ws[k][iv, iu]; val = np.isfinite(sd)
                empty += val & (sd < -TR) & (w > 0.35)
                near = val & (np.abs(sd) < TR); inside &= ~val | (sd >= TR)
                num += np.where(near, sd * w, 0); den += np.where(near, w, 0)
            f = np.where(den > 1e-3, num / np.maximum(den, 1e-3), np.where(inside, TR, -TR))
            f[(empty >= S['carve_votes']) | ~hull[iy]] = -TR; F[iy] = f
        return F

def iou(a, b): return float((a & b).sum() / max((a | b).sum(), 1))

def align(rig, act, rounds=3):  # shift each view (not the first) to best match the hull carved by the others
    K = int(np.ceil(0.06 / rig.vox))
    for _ in range(rounds):
        _, P = rig.hulls(act)
        for k, v in enumerate(rig.V):
            if k == 0: continue
            gm = v["gm"]; best = (iou(gm, P[k]), 0, 0)
            for a in range(-K, K + 1):
                for b in range(-K, K + 1):
                    q = iou(np.roll(gm, (a, b), (0, 1)), P[k])
                    if q > best[0]: best = (q, a, b)
            v["dr"] += best[1] * rig.vox / rig.px; v["dc"] -= best[2] * rig.vox / rig.px
        rig.regrid()

def runs(r):
    d = np.diff(np.r_[0, r.astype(np.int8), 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))

def warp_pairs(rig, act):
    """Opposite views (yaw 180 apart, level) must have mirror-identical silhouettes; drawings never do
    (leg spacing differs front vs back), so warp the second view row by row onto the first."""
    for a in act:
        for b in act:
            A, B = rig.V[a], rig.V[b]
            if a == b or max(abs(A["pitch"]), abs(B["pitch"])) > 1 or A["yaw"] >= 180: continue
            if abs((B["yaw"] - A["yaw"]) % 360 - 180) > 1: continue
            dst, src, n = A["gm"][:, ::-1], B["gm"], rig.nu; ar = np.arange(n, dtype=float)
            for i in range(rig.nv):
                rd, rs = runs(dst[i]), runs(src[i])
                if not rd or not rs: continue
                if len(rd) != len(rs): rd, rs = [(rd[0][0], rd[-1][1])], [(rs[0][0], rs[-1][1])]
                mc = ar.copy()
                for (p, q), (c, d) in zip(rd, rs): mc[p:q + 1] = c + (ar[p:q + 1] - p) * (d - c) / max(q - p, 1)
                B["gd"][i] = np.interp(mc, ar, B["gd"][i]); B["Umap"][i] = np.interp(mc, ar, rig.Ug)
            B["gm"] = dst.copy()

def calibrate(rig, v, zb):
    """Depth models give relative depth with a top-to-bottom tilt: height = b*disp + cubic(height),
    fitted so each row's nearest point matches the visual hull's (exact where the other silhouettes touch)."""
    er = ndi.binary_erosion(v["gm"], iterations=2 if rig.vox < 0.005 else 1)
    yn = np.clip(rig.Vg, 0, rig.H) / rig.H
    T = zb.max(1); dm = np.where(er, v["gd"], -np.inf).max(1); ok = np.isfinite(T) & np.isfinite(dm)
    A = np.stack([dm, np.ones_like(yn), yn, yn ** 2, yn ** 3], 1)[ok]; t = T[ok]; w = np.ones(len(t))
    if len(t) < 10: sys.exit(f"view {v['name']}: too little overlap with the other views")
    for _ in range(10):  # robust (Huber-like) refit
        sol, *_ = np.linalg.lstsq(A * w[:, None], t * w, rcond=None); r = A @ sol - t
        c = 1.5 * np.median(np.abs(r)) + 1e-4; w = np.sqrt(np.minimum(1, c / np.maximum(np.abs(r), 1e-9)))
    poly = sol[1] + sol[2] * yn + sol[3] * yn ** 2 + sol[4] * yn ** 3
    return np.where(er, sol[0] * v["gd"] + poly[:, None], np.nan), float(np.sqrt(np.mean((A @ sol - t) ** 2)) * 1000)

def facing(H, vox):
    gy, gx = np.gradient(np.nan_to_num(H), vox); w = 1 / np.sqrt(1 + gx ** 2 + gy ** 2); w[~np.isfinite(H)] = 0
    return w

# ---------------------------------------------------------------- mesh, face relief, texture
def face_relief(v, S, cache, px):
    """The full-body pass sees the face at ~40 px: re-run depth on a 4x head crop, keep only its fine detail."""
    m = v["m"]; rows = np.where(m.any(1))[0]; top, bot = rows[0], rows[-1]
    r0, r1 = top, top + int(0.15 * (bot - top)); cols = np.where(m[r0:r1].any(0))[0]; c0, c1 = cols[0], cols[-1]
    crop = v["geo"].crop((c0, r0, c1 + 1, r1 + 1)); big = crop.resize((crop.width * 4, crop.height * 4), Image.LANCZOS)
    d = np.array(Image.fromarray(depth_of(big, S, cache, "face")).resize(crop.size, Image.BILINEAR), np.float64)
    mk = m[r0:r1 + 1, c0:c1 + 1]; lo, hi = np.percentile(d[mk], [2, 98]); d = (d - lo) / (hi - lo + 1e-9)
    hp = d - ndi.gaussian_filter(d, crop.width * 0.12); lo, hi = np.percentile(hp[mk], [2, 98])
    hp = hp / (hi - lo + 1e-9) * 0.03 * S["height_m"] / 1.65
    yy, xx = np.mgrid[0:crop.height, 0:crop.width]  # feather: strongest in the face oval
    fe = np.exp(-(((yy - crop.height * 0.62) / (crop.height * 0.33)) ** 2 + ((xx - crop.width / 2) / (crop.width * 0.30)) ** 2) ** 2)
    rel = np.zeros(m.shape); rel[r0:r1 + 1, c0:c1 + 1] = hp * fe * mk
    return rel

def to_px(v, P, px, rig=None, tex=False):  # world points -> (row, col) in the view's geometry or texture image
    U, Vv = P @ v["r"], P @ v["u"]
    if not tex: return v["bot"] - Vv / px + v["dr"], v["cen"] + U / px + v["dc"]
    bt, ct, ht = v["tframe"]; st = px * v["hpx"] / ht
    U = ndi.map_coordinates(v["Umap"], [(Vv - rig.Vg[0]) / rig.vox, (U - rig.Ug[0]) / rig.vox], order=1, mode="nearest")
    return bt - Vv / st + v["dr"] * px / st, ct + U / st + v["dc"] * px / st

def make_mesh(F, rig, S, cache, quick):
    v_, f_, _, _ = marching_cubes(F, 0.0, spacing=(rig.vox,) * 3)
    P = np.stack([v_[:, 1] + rig.xs[0], v_[:, 0] + rig.ys[0], v_[:, 2] + rig.xs[0]], 1)
    m = trimesh.Trimesh(P, f_[:, [0, 2, 1]], process=True)
    m = max(m.split(only_watertight=False), key=lambda p: len(p.faces))
    trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=15)
    front = next((v for v in rig.V if v["yaw"] == 0 and abs(v["pitch"]) < 1), None)
    if S["face_relief"] and front is not None and not quick:
        rel = face_relief(front, S, cache, rig.px); vx = m.vertices.copy()
        dz = ndi.map_coordinates(rel, list(to_px(front, vx, rig.px)), order=1)
        vx[:, 2] += dz * np.clip(m.vertex_normals[:, 2], 0, 1) ** 1.5 * (vx[:, 1] > 0.79 * rig.H); m.vertices = vx
    import fast_simplification
    if len(m.faces) > S["target_faces"]:
        vv, ff = fast_simplification.simplify(m.vertices.astype(np.float32), m.faces.astype(np.int32),
                                              target_reduction=1 - S["target_faces"] / len(m.faces))
        m = trimesh.Trimesh(vv, ff, process=True)
    trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=5)
    if m.volume < 0: m.invert()
    return m

def bake(m, rig, act, TEX, nsamp):
    """UV-unwrap and paint each texel from the detailed views that see it, weighted toward head-on views."""
    import xatlas
    vmap, T, uv = xatlas.parametrize(m.vertices, m.faces); P = m.vertices[vmap]; N = m.vertex_normals[vmap]
    tid = np.zeros((TEX, TEX), np.int32); pu = uv * (TEX - 1); pu[:, 1] = TEX - 1 - pu[:, 1]; pts = np.round(pu * 16).astype(np.int32)
    for i, t in enumerate(T): cv2.fillConvexPoly(tid, pts[t], int(i + 1), cv2.LINE_8, 4)
    yy, xx = np.nonzero(tid); Pt = np.empty((len(yy), 3), np.float32); Nt = np.empty_like(Pt)
    for s0 in range(0, len(yy), 1 << 20):  # barycentric interpolation per texel, chunked to bound memory
        sl = slice(s0, s0 + (1 << 20)); t = tid[yy[sl], xx[sl]] - 1; a, b, c = (pu[T[t]][:, j] for j in range(3))
        q = np.stack([xx[sl], yy[sl]], 1).astype(float); v0, v1, v2 = b - a, c - a, q - a
        d00, d01, d11, d20, d21 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1), (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = d00 * d11 - d01 ** 2; den[np.abs(den) < 1e-12] = 1e-12
        w1 = (d11 * d20 - d01 * d21) / den; w2 = (d00 * d21 - d01 * d20) / den
        B = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, 1); B /= B.sum(1, keepdims=True)
        Pt[sl] = (P[T[t]] * B[:, :, None]).sum(1); n_ = (N[T[t]] * B[:, :, None]).sum(1)
        Nt[sl] = n_ / (np.linalg.norm(n_, axis=1, keepdims=True) + 1e-9)
    del tid
    samp, _ = trimesh.sample.sample_surface(m, nsamp)
    n = len(Pt); acc = np.zeros(n, np.float32); col = np.zeros((n, 3), np.float32); best = np.full(n, -9., np.float32); bestc = np.zeros((n, 3), np.float32)
    for k in act:
        v = rig.V[k]; img = v["tex"]; h, w = img.shape[:2]; mk = ndi.binary_erosion(v["mt"], iterations=2)
        cl = lambda r_, c_: (np.clip(np.rint(r_).astype(int), 0, h - 1), np.clip(np.rint(c_).astype(int), 0, w - 1))
        zb = np.full((h, w), -9.); np.maximum.at(zb, cl(*to_px(v, samp, rig.px, rig, True)), samp @ v["c"]); zb = ndi.grey_dilation(zb, size=3)
        r_, c_ = to_px(v, Pt, rig.px, rig, True); ri, ci = cl(r_, c_)
        vis = (Pt @ v["c"] >= zb[ri, ci] - 0.012) & mk[ri, ci]; fa = np.clip(Nt @ v["c"], 0, 1); wt = np.where(vis, fa ** 4, 0)
        C = np.stack([ndi.map_coordinates(img[..., ch], [r_, c_], order=1) for ch in range(3)], 1)
        acc += wt; col += wt[:, None] * C; sc = fa + 0.5 * vis; up = sc > best; best[up] = sc[up]; bestc[up] = C[up]
    out = np.where(acc[:, None] > 1e-4, col / np.maximum(acc, 1e-9)[:, None], bestc)
    tex = np.zeros((TEX, TEX, 3), np.float32); has = np.zeros((TEX, TEX), bool); tex[yy, xx] = out; has[yy, xx] = True
    i0, i1 = ndi.distance_transform_edt(~has, return_distances=False, return_indices=True); tex = tex[i0, i1]  # pad islands
    img = Image.fromarray(np.clip(tex, 0, 255).astype(np.uint8))
    mesh = trimesh.Trimesh(P, T, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=img, metallicFactor=0.0, roughnessFactor=0.8))
    return mesh, np.asarray(img), uv

# ---------------------------------------------------------------- tiny orthographic renderer (scores, sheet, benchmark)
def render(mesh, v, px, shape, fcol=None):
    r_, c_ = to_px(v, mesh.vertices, px); pts = np.round(np.stack([c_, r_], 1)[mesh.faces] * 16).astype(np.int32)
    fn = mesh.face_normals; g = (mesh.vertices @ v["c"])[mesh.faces].mean(1); vis = np.where(fn @ v["c"] > 0)[0]
    light = v["c"] + 0.5 * v["u"] + 0.3 * v["r"]; sh = np.clip(fn @ (light / np.linalg.norm(light)), 0, 1)
    col = (np.full((len(fn), 3), 205.) * (0.3 + 0.7 * sh)[:, None]) if fcol is None else fcol * (0.65 + 0.35 * sh)[:, None]
    img = np.full(shape + (3,), 255, np.uint8)
    for i in vis[np.argsort(g[vis])]: cv2.fillConvexPoly(img, pts[i], col[i].tolist(), cv2.LINE_8, 4)  # painter's algorithm
    return img

def silhouette(mesh, v, px, shape):
    r_, c_ = to_px(v, mesh.vertices, px); pts = np.round(np.stack([c_, r_], 1)[mesh.faces] * 16).astype(np.int32)
    img = np.zeros(shape, np.uint8)
    for p in pts: cv2.fillConvexPoly(img, p, 1, cv2.LINE_8, 4)
    return img > 0

# ---------------------------------------------------------------- pipeline
def run(S, base, out, quick):
    out.mkdir(parents=True, exist_ok=True); cache = out / "cache"; cache.mkdir(exist_ok=True)
    V, px = load_views(S, base, cache); vox = S["voxel_mm"] / 1000; TR = S["trunc_mm"] / 1000
    rig = Rig(V, px, S["height_m"], vox); act = list(range(len(V)))
    align(rig, act); warp_pairs(rig, act)
    _, P = rig.hulls(act); loo = [iou(v["gm"], P[k]) for k, v in enumerate(V)]
    act = [k for k in act if loo[k] >= S["min_iou"]]  # consistency check: drop views the others disagree with
    if len(act) < 2: sys.exit(f"views disagree (leave-one-out IoU {[round(x, 2) for x in loo]}): check yaw/pitch and mirroring")
    hull, _ = rig.hulls(act)
    H0, fit = {}, {}
    for k in act: H0[k], fit[k] = calibrate(rig, V[k], rig.project(hull, V[k]))
    Hs = {k: H0[k].copy() for k in act}; Ws = {k: facing(H0[k], vox) for k in act}
    for it in range(S["refine_iters"] + 1):
        F = rig.fuse(act, Hs, Ws, TR, hull, S)
        if it == S["refine_iters"]: break
        occ = F > 0
        for k in act:  # pull each view toward the fused consensus with a smooth, low-frequency correction
            vis = rig.project(occ, V[k]); ok = np.isfinite(vis) & np.isfinite(Hs[k]); r = np.where(ok, vis - Hs[k], 0)
            sg = 0.05 / vox; Hs[k] = Hs[k] + 0.7 * ndi.gaussian_filter(r, sg) / np.maximum(ndi.gaussian_filter(ok.astype(float), sg), 1e-3)
    F = ndi.gaussian_filter(F, 1.0); occ = F > 0; lab, n = ndi.label(occ)
    if n == 0: sys.exit("fusion produced an empty volume")
    keep = 1 + np.argmax(ndi.sum(occ, lab, range(1, n + 1))); F[(lab != keep) & occ] = -TR; occ = lab == keep
    vis = {k: rig.project(occ, V[k]) for k in act}
    dep = {k: float(np.sqrt(np.nanmean(np.where(np.isfinite(vis[k]) & np.isfinite(H0[k]), (vis[k] - H0[k]) ** 2, np.nan))) * 1000) for k in act}
    thick = {}
    for a in act:
        for b in act:
            A, B = V[a], V[b]
            if A["yaw"] < 180 and max(abs(A["pitch"]), abs(B["pitch"])) < 1 and abs((B["yaw"] - A["yaw"]) % 360 - 180) < 1:
                tv, tf = H0[a] + H0[b][:, ::-1], vis[a] + vis[b][:, ::-1]; ok = np.isfinite(tv) & np.isfinite(tf)
                thick[f"{A['name']}/{B['name']}"] = round(float(np.sqrt(np.mean((tv[ok] - tf[ok]) ** 2)) * 1000), 1)
    m = make_mesh(F, rig, S, cache, quick)
    mesh, tex, uv = bake(m, rig, act, S["texture_size"], 400000 if quick else 2500000)
    glb = out / "model.glb"; mesh.export(glb)
    # scores + one comparison sheet
    ti = (uv[mesh.faces].mean(1) * [tex.shape[1] - 1, -(tex.shape[0] - 1)] + [0, tex.shape[0] - 1]).astype(int)
    fcol = tex[ti[:, 1], ti[:, 0]].astype(float); views, tiles = {}, []
    for k, v in enumerate(V):
        sh = v["m"].shape; sil = silhouette(mesh, v, px, sh)
        views[v["name"]] = dict(yaw=v["yaw"], pitch=v["pitch"], used=k in act, silhouette_iou=round(iou(sil, v["m"]), 3),
                                loo_iou=round(loo[k], 3), depth_rmse_mm=round(dep.get(k, float("nan")), 1),
                                calib_rmse_mm=round(fit.get(k, float("nan")), 1), offset_px=[round(v["dr"], 1), round(v["dc"], 1)])
        tl = [Image.fromarray(v["tex"].astype(np.uint8)), Image.fromarray(render(mesh, v, px, sh, fcol)), Image.fromarray(render(mesh, v, px, sh))]
        tiles.append([t.resize((int(320 * t.width / t.height), 320)) for t in tl])
    W = sum(t[0].width for t in tiles); sheet = Image.new("RGB", (W, 960), "white"); x = 0; dr = ImageDraw.Draw(sheet)
    for (v, tl) in zip(V, tiles):
        for j, t in enumerate(tl): sheet.paste(t, (x, j * 320))
        dr.text((x + 4, 4), f"{v['name']} yaw {v['yaw']:g} IoU {views[v['name']]['silhouette_iou']}", fill="black"); x += tl[0].width
    sheet.save(out / "compare.png")
    used = [views[V[k]["name"]] for k in act]
    sc = dict(model=str(glb), faces=len(mesh.faces), height_m=round(float(mesh.extents[1]), 3), voxel_mm=S["voxel_mm"],
              mean_silhouette_iou=round(float(np.mean([u["silhouette_iou"] for u in used])), 3),
              mean_depth_rmse_mm=round(float(np.mean([u["depth_rmse_mm"] for u in used])), 1), thickness_rmse_mm=thick, views=views)
    json.dump(sc, open(out / "scores.json", "w"), indent=1)
    return sc

def summary(sc):
    print(f"model {sc['model']}  faces {sc['faces']}  height {sc['height_m']} m  voxel {sc['voxel_mm']} mm")
    print(f"mean silhouette IoU {sc['mean_silhouette_iou']}  mean depth rmse {sc['mean_depth_rmse_mm']} mm  thickness rmse {sc['thickness_rmse_mm']}")
    for n, v in sc["views"].items():
        print(f"  {n:<14} yaw {v['yaw']:>5g} pitch {v['pitch']:>3g}  IoU {v['silhouette_iou']:.3f}  loo {v['loo_iou']:.3f}  depth {v['depth_rmse_mm']} mm" + ("" if v["used"] else "  DROPPED (inconsistent)"))

# ---------------------------------------------------------------- benchmark: known mesh -> renders -> pipeline -> distance
def bench(S, mesh_path, out, quick):
    gt = trimesh.load(mesh_path, force="mesh"); gt.apply_translation(-gt.bounds.mean(0))
    gt.apply_scale(S["height_m"] / gt.extents[1]); gt.apply_translation([0, -gt.bounds[0, 1], 0])
    cams = [dict(yaw=c.get("yaw", 0), pitch=c.get("pitch", 0)) for c in S.get("view", [])] or [dict(yaw=y, pitch=0) for y in range(0, 360, 45)]
    vd = out / "bench_views"; vd.mkdir(parents=True, exist_ok=True); px = S["height_m"] / (0.9 * 1280); views = []
    for c in cams:
        r, u, cv = cam(c["yaw"], c["pitch"]); v = dict(r=r, u=u, c=cv, bot=1216.0, cen=360.0, dr=0.0, dc=0.0)
        f = vd / f"yaw{c['yaw']:g}_pitch{c['pitch']:g}.png"; Image.fromarray(render(gt, v, px, (1280, 720))).save(f)
        views.append(dict(image=str(f.resolve()), name=f.stem, **c))
    sc = run({**S, "view": views}, out, out / "bench_run", quick)
    pred = trimesh.load(sc["model"], force="mesh"); a = gt.sample(60000); b = pred.sample(60000)
    for _ in range(15):  # translation-only ICP (both are already scaled to height_m, feet at 0)
        d, i = cKDTree(a).query(b); keep = d < np.percentile(d, 90); b += (a[i[keep]] - b[keep]).mean(0)
    dab, dba = cKDTree(b).query(a)[0] * 1000, cKDTree(a).query(b)[0] * 1000
    bands = dict(lower_legs=(0, .25), upper_legs=(.25, .47), hips=(.47, .58), torso=(.58, .85), head=(.85, 1.01))
    H = S["height_m"]; reg = {}
    for n, (lo, hi) in bands.items():
        ia = (a[:, 1] / H >= lo) & (a[:, 1] / H < hi); ib = (b[:, 1] / H >= lo) & (b[:, 1] / H < hi)
        if ia.any() and ib.any(): reg[n] = dict(chamfer_mm=round(float((dab[ia].mean() + dba[ib].mean()) / 2), 1), hausdorff_mm=round(float(max(dab[ia].max(), dba[ib].max())), 1))
    sc["benchmark"] = dict(ground_truth=str(mesh_path), chamfer_mm=round(float((dab.mean() + dba.mean()) / 2), 1),
                           hausdorff_mm=round(float(max(dab.max(), dba.max())), 1), regions=reg)
    json.dump(sc, open(out / "bench_run" / "scores.json", "w"), indent=1)
    return sc

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("settings"); ap.add_argument("--quick", action="store_true", help="low-res test run")
    ap.add_argument("--out", help="output folder (default: settings 'out')"); ap.add_argument("--bench", metavar="MESH", help="ground-truth benchmark with a known GLB/OBJ")
    a = ap.parse_args(); sp = Path(a.settings).resolve()
    S = {**DEFAULTS, **tomllib.loads(sp.read_text())}
    if a.quick: S.update(QUICK)
    out = Path(a.out) if a.out else sp.parent / S["out"]
    if a.bench:
        sc = bench(S, Path(a.bench).resolve(), out, a.quick); summary(sc); b = sc["benchmark"]
        print(f"benchmark chamfer {b['chamfer_mm']} mm  hausdorff {b['hausdorff_mm']} mm  " + "  ".join(f"{k} {v['chamfer_mm']}" for k, v in b["regions"].items()))
    else:
        if len(S.get("view", [])) < 2: sys.exit("settings need at least two [[view]] entries")
        summary(run(S, sp.parent, out, a.quick))
    print(f"compare sheet {out / ('bench_run' if a.bench else '') / 'compare.png'}")

if __name__ == "__main__":
    main()
