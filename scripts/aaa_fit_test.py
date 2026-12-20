"""Feasibility test: an AAA-style beamlet dose model fitted to PortPy's Eclipse beamlet matrices.

Research use only. The goal is an open-source dose engine whose beamlet dose matrix matches
Eclipse's. pyRadPlan's SVD pencil beam scales density only along the beam. Eclipse's AAA also
scales its lateral scatter kernels by the density between the beamlet and the point. This test
asks whether that lateral scaling closes the gap pyRadPlan leaves for soft tissue in lung (the
GTV, -3.3 Gy at D95 on Lung_Patient_51).

Model (after Tillikainen et al. 2008, simplified). For beamlet b and point P:

    D_b(P) = (SAD / t)^2 * I(z_rad) * [ F_1 + c_2(z_rad) F_2 + c_3(z_rad) F_3 ]

- t: distance from the source along the beam axis. z_rad: water-equivalent depth along the
  beamlet's central ray, at P's t.
- I(z): the depth curve (piecewise linear, fitted).
- F_k: a Gaussian kernel integrated over the beamlet's aperture (projected to depth t). Its width
  combines a geometric blur sigma_g (source size; not density scaled) with a transport width
  sigma_k / s, where s is the mean relative density along the line from the beamlet's central ray
  to P ("lateral" model). Each beamlet is weighted by its mean of the jaw opening, whose edges are
  blurred (fitted width) with a fitted transmission behind the jaws. The "1D" model sets s = 1, i.e. density counts
  only along the beam, like pyRadPlan.

Parameters are fitted on beamlets of 4 beams. The 3 other beams are held out. The plan (the
Dec 1 fluence on PortPy's beamlets) is then computed with every beamlet and compared on
PortPy's own dose voxels: PortPy (Eclipse), the two models and pyRadPlan.

    .venv/bin/python scripts/aaa_fit_test.py --patient Lung_Patient_51
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.special import erf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rt_agent.dicom.ct_grid import dicom_ct_geometry, portpy_dose_lattice  # noqa: E402
from rt_agent.dicom.validate import gamma_pass_rate  # noqa: E402

SAD = 1000.0
TRAIN_BEAMS = (0, 2, 4, 6)
N_TRAIN_BEAMLETS = 25           # per training beam
LOW_KEEP = 0.15                 # fraction of low-dose points kept in the fit (reweighted)
T_GRID = np.arange(650.0, 1400.0, 1.0)
KNOTS = np.r_[0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 22, 26, 30, 35, 40, np.arange(50, 401, 10)].astype(float)
N_LAT = 5                       # density samples on the beamlet-to-point line
ORGANS = ["PTV", "GTV", "CORD", "ESOPHAGUS", "HEART", "LUNG_L", "LUNG_R", "LUNGS_NOT_GTV"]
JUDGE = {"PTV": "D95", "GTV": "D95", "CORD": "Dmax", "ESOPHAGUS": "Dmax", "HEART": "mean",
         "LUNG_L": "mean", "LUNG_R": "mean", "LUNGS_NOT_GTV": "mean"}

# name: (initial, lower, upper)
PARAMS = {"sigg": (1.0, 0.2, 6.0), "sig1": (1.0, 0.1, 8.0), "sig2a": (6.0, 1.5, 40.0), "sig2b": (0.02, 0.0, 0.3),
          "sig3a": (30.0, 8.0, 200.0), "sig3b": (0.05, 0.0, 1.0),
          "c2a": (0.3, 0.0, 3.0), "c2b": (0.1, -1.0, 3.0), "c3a": (0.05, 0.0, 1.5), "c3b": (0.05, -0.5, 1.5), "sjawx": (2.0, 0.3, 8.0), "sjawy": (2.0, 0.3, 8.0), "tjaw": (0.02, 0.0, 0.15),
          # jaw edge offsets from the metadata positions (mm, iso plane): the data decide where the edge is
          "ox0": (0.0, -6.0, 6.0), "ox1": (0.0, -6.0, 6.0), "oy0": (0.0, -6.0, 6.0), "oy1": (0.0, -6.0, 6.0)}
PNAMES = list(PARAMS)


def hu_to_density(hu):
    """Relative (electron) density from HU: water 1, air 0, bone ~1.55 at 1000 HU."""
    return np.interp(hu, [-1000.0, 0.0, 1000.0, 3000.0], [0.0, 1.0, 1.55, 2.65]).astype(np.float32)


def dvh(v):
    if len(v) == 0:
        return {m: float("nan") for m in ("mean", "Dmax", "D5", "D95")}
    s = np.sort(v)[::-1]
    q = lambda p: float(s[min(len(s) - 1, int(np.ceil(p / 100 * len(s))) - 1)])  # noqa: E731
    return {"mean": float(s.mean()), "Dmax": float(s[0]), "D5": q(5), "D95": q(95)}


# ----------------------------------------------------------------------------- data
class Patient:
    def __init__(self, pid: str):
        self.pid = pid
        self.pdir = ROOT / "data" / "data" / pid
        with h5py.File(self.pdir / "OptimizationVoxels_Data.h5") as f:
            self.X = f["voxel_coordinate_XYZ_mm"][:].astype(np.float64)
            self.vmap = f["ct_to_dose_voxel_map"][:]
        with h5py.File(self.pdir / "CT_Data.h5") as f:
            hu = f["ct_hu_3d"][:]
        with h5py.File(self.pdir / "StructureSet_Data.h5") as f:
            skin = f["BODY"][:].astype(bool)          # filled body (SKIN is a thin shell)
            self.masks_ct = {n: f[n][:].astype(bool) for n in ORGANS if n in f}
        self.geom = dicom_ct_geometry(ROOT / "data" / "dicom" / pid)      # true CT frame
        if tuple(self.geom["shape_zyx"]) != hu.shape:
            raise RuntimeError("DICOM CT and PortPy CT differ in shape")
        self.rho = hu_to_density(hu) * skin            # outside the body (couch, air) ignored
        self.beams = json.loads((self.pdir / "PlannerBeams.json").read_text())["IDs"]
        self.meta = {b: json.loads((self.pdir / "Beams" / f"Beam_{b}_MetaData.json").read_text()) for b in self.beams}
        # organ membership of dose voxels: >= half of the voxel's CT voxels inside the organ
        sel = self.vmap >= 0
        idx = self.vmap[sel]
        n = np.bincount(idx, minlength=len(self.X)).astype(float)
        self.organ_vox = {k: np.flatnonzero(np.bincount(idx, m[sel].astype(float), minlength=len(self.X))
                                            >= 0.5 * np.maximum(n, 1)) for k, m in self.masks_ct.items()}

    def density_at(self, P):
        """Trilinear density at world points P (..., 3)."""
        o, s = self.geom["origin_xyz"], self.geom["spacing_xyz"]
        c = (P - o) / s
        return map_coordinates(self.rho, [c[..., 2].ravel(), c[..., 1].ravel(), c[..., 0].ravel()],
                               order=1, mode="constant", cval=0.0).reshape(P.shape[:-1])

    def beam(self, b):
        m = self.meta[b]
        g = np.deg2rad(m["gantry_angle"])
        if m.get("couch_angle", 0) or m.get("collimator_angle", 0):
            raise RuntimeError("couch/collimator rotation not handled")
        iso = np.array([m["iso_center"][k] for k in ("x_mm", "y_mm", "z_mm")])
        S = iso + m["SAD_mm"] * np.array([np.sin(g), -np.cos(g), 0.0])
        with h5py.File(self.pdir / "Beams" / f"Beam_{b}_Data.h5") as f:
            bl = {k: f[f"beamlets/{k}"][:, 0] for k in ("position_x_mm", "position_y_mm", "width_mm", "height_mm")}
            A = f["inf_matrix_full"][:]
        supp = np.flatnonzero(np.any(A != 0, axis=1))
        n = (iso - S) / np.linalg.norm(iso - S)
        u, v = np.array([np.cos(g), np.sin(g), 0.0]), np.array([0.0, 0.0, 1.0])
        r = self.X[supp] - S
        t = r @ n
        jp = m["jaw_position"]
        jaw_x = (min(jp["top_left_x_mm"], jp["bottom_right_x_mm"]), max(jp["top_left_x_mm"], jp["bottom_right_x_mm"]))
        jaw_y = (min(jp["top_left_y_mm"], jp["bottom_right_y_mm"]), max(jp["top_left_y_mm"], jp["bottom_right_y_mm"]))
        return {"id": b, "gantry": m["gantry_angle"], "jaw_x": jaw_x, "jaw_y": jaw_y, "S": S, "iso": iso, "n": n, "u": u, "v": v,
                "bx": bl["position_x_mm"], "by": bl["position_y_mm"], "w": bl["width_mm"], "h": bl["height_mm"],
                "A": A[supp], "supp": supp, "t": t, "px": (r @ u) * SAD / t, "py": (r @ v) * SAD / t}

    def geometry(self, B, j, rows=None):
        """Pair geometry of beamlet j of beam B with its support voxels (or the subset `rows`)."""
        rows = np.arange(len(B["supp"])) if rows is None else rows
        S, n = B["S"], B["n"]
        d = B["iso"] + B["bx"][j] * B["u"] + B["by"][j] * B["v"] - S
        d /= np.linalg.norm(d)
        cos = d @ n
        ray = S + d[None] * (T_GRID / cos)[:, None]
        zr_tab = np.concatenate([[0.0], np.cumsum(0.5 * (lambda r: r[1:] + r[:-1])(self.density_at(ray)))]) / cos
        t = B["t"][rows]
        P = self.X[B["supp"][rows]]
        C = S + d[None] * (t / cos)[:, None]
        fr = (np.arange(N_LAT) + 0.5) / N_LAT
        s = self.density_at(C[:, None, :] + (P - C)[:, None, :] * fr[None, :, None]).mean(1)
        sc = t / SAD
        jx, jy = B["jaw_x"], B["jaw_y"]
        f32 = lambda v: np.float32(v)  # noqa: E731
        return {"dx": ((B["px"][rows] - B["bx"][j]) * sc).astype(np.float32),
                "dy": ((B["py"][rows] - B["by"][j]) * sc).astype(np.float32),
                "w": (B["w"][j] * sc).astype(np.float32), "h": (B["h"][j] * sc).astype(np.float32),
                # beamlet edges and jaw edges, iso-plane mm (for the jaw opening factor)
                "bx0": f32(B["bx"][j] - B["w"][j] / 2), "bx1": f32(B["bx"][j] + B["w"][j] / 2),
                "by0": f32(B["by"][j] - B["h"][j] / 2), "by1": f32(B["by"][j] + B["h"][j] / 2),
                "jx0": f32(jx[0]), "jx1": f32(jx[1]), "jy0": f32(jy[0]), "jy1": f32(jy[1]),
                "zr": np.interp(t, T_GRID, zr_tab).astype(np.float32),
                "s": np.clip(s, 0.02, 3.0).astype(np.float32),
                "invsq": ((SAD / t) ** 2).astype(np.float32)}


# ----------------------------------------------------------------------------- model
def kernel_sum(g, th, lateral: bool):
    """(SAD/t)^2 [F1 + c2 F2 + c3 F3] for pair geometry g and parameters th (dict)."""
    s = g["s"] if lateral else 1.0
    zr = g["zr"]

    def F(sig):
        # geometric blur (source size, voxel size) is not density scaled; transport width is (sig / s)
        a = 1.0 / (np.sqrt(2.0) * np.sqrt(th["sigg"] ** 2 + (sig / s) ** 2))
        fx = 0.5 * (erf((g["dx"] + 0.5 * g["w"]) * a) - erf((g["dx"] - 0.5 * g["w"]) * a))
        fy = 0.5 * (erf((g["dy"] + 0.5 * g["h"]) * a) - erf((g["dy"] - 0.5 * g["h"]) * a))
        return fx * fy

    # jaw opening factor: the beamlet's mean of the jaw-opening profile blurred by sjaw, plus transmission
    def mean_open(a0, a1, j0, j1, sj):
        k = np.sqrt(2.0) * sj
        prim = lambda z: z * erf(z) + np.exp(-z * z) / np.sqrt(np.pi)  # noqa: E731  integral of erf
        m = lambda c: 0.5 * k * (prim((a1 - c) / k) - prim((a0 - c) / k)) / (a1 - a0)  # noqa: E731
        return m(j0) - m(j1)

    op = (mean_open(g["bx0"], g["bx1"], g["jx0"] + th["ox0"], g["jx1"] + th["ox1"], th["sjawx"])
          * mean_open(g["by0"], g["by1"], g["jy0"] + th["oy0"], g["jy1"] + th["oy1"], th["sjawy"]))
    fopen = th["tjaw"] + (1.0 - th["tjaw"]) * op
    zc = zr / 100.0
    c2 = np.clip(th["c2a"] + th["c2b"] * zc, 0, None)
    c3 = np.clip(th["c3a"] + th["c3b"] * zc, 0, None)
    return fopen * g["invsq"] * (F(th["sig1"]) + c2 * F(th["sig2a"] + th["sig2b"] * zr) + c3 * F(th["sig3a"] + th["sig3b"] * zr))


def hat_basis(zr):
    """Piecewise-linear basis on KNOTS (sparse, 2 entries per row)."""
    z = np.clip(zr, KNOTS[0], KNOTS[-1] - 1e-6)
    i = np.clip(np.searchsorted(KNOTS, z, side="right") - 1, 0, len(KNOTS) - 2)
    f = (z - KNOTS[i]) / (KNOTS[i + 1] - KNOTS[i])
    n = len(z)
    return sp.csr_matrix((np.r_[1 - f, f], (np.r_[np.arange(n), np.arange(n)], np.r_[i, i + 1])),
                         shape=(n, len(KNOTS)))


def depth_values(zr, alpha):
    return hat_basis(zr) @ alpha


def fit(train, lateral: bool, log):
    """Variable projection: the depth curve is linear given the kernel parameters."""
    Bz = hat_basis(train["zr"])
    y, wt = train["y"], train["wt"]

    def solve(x):
        th = dict(zip(PNAMES, x))
        G = kernel_sum(train, th, lateral)
        Z = sp.diags(G * wt) @ Bz
        M = (Z.T @ Z).toarray() + 1e-9 * np.eye(len(KNOTS))
        alpha = np.linalg.solve(M, Z.T @ (y * wt))
        return np.clip(alpha, 0, None), Z

    def resid(x):
        alpha, Z = solve(x)
        return Z @ alpha - y * wt

    x0 = np.array([PARAMS[k][0] for k in PNAMES])
    lo = np.array([PARAMS[k][1] for k in PNAMES])
    hi = np.array([PARAMS[k][2] for k in PNAMES])
    t0 = time.time()
    res = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac", diff_step=1e-3, max_nfev=150)
    alpha, _ = solve(res.x)
    rel = float(np.linalg.norm(res.fun) / np.linalg.norm(y * wt))
    log(f"  fit ({'lateral' if lateral else '1D'}): {res.nfev} evaluations, {time.time() - t0:.0f} s, "
        f"weighted relative residual {rel:.4f}")
    return {"theta": dict(zip(PNAMES, map(float, res.x))), "alpha": alpha, "train_rel_residual": rel}


# ----------------------------------------------------------------------------- run
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--patient", default="Lung_Patient_51")
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()
    out = ROOT / "results" / "aaa_test" / args.patient
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "w")

    def log(*a):
        s = " ".join(map(str, a))
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    rng = np.random.default_rng(args.seed)
    pt = Patient(args.patient)
    log(f"{args.patient}: {len(pt.X)} dose voxels, beams {pt.beams}, train beams {TRAIN_BEAMS}")

    # ---- training set
    parts = []
    for b in TRAIN_BEAMS:
        B = pt.beam(b)
        for j in rng.choice(len(B["bx"]), N_TRAIN_BEAMLETS, replace=False):
            y = B["A"][:, j].astype(np.float64)
            ymax = y.max()
            hi = y > 0.02 * ymax
            keep = hi | (rng.random(len(y)) < LOW_KEEP)
            rows = np.flatnonzero(keep)
            g = pt.geometry(B, j, rows)
            g["y"] = y[rows]
            g["wt"] = np.where(hi[rows], 1.0, np.sqrt(1 / LOW_KEEP)) / ymax
            parts.append(g)
        log(f"  beam {b}: training geometry done")
        del B
    train = {k: np.concatenate([np.broadcast_to(p[k], p["dx"].shape) for p in parts]) for k in parts[0]}
    del parts
    log(f"training points: {len(train['y'])}")

    models = {"lateral": fit(train, True, log), "1D": fit(train, False, log)}
    del train

    # ---- evaluation on every beam: per-beamlet error, open field, plan
    pb = np.load(ROOT / "results" / "ct_grid" / args.patient / "plan" / "per_beam.npz")
    plan = json.loads((ROOT / "results" / "ct_grid" / args.patient / "plan" / "plan.json").read_text())
    k, nfx = float(plan["k"]), int(plan["n_fractions"])
    tab = pb["portpy_beamlets"]                                      # beam_id, gantry, local_id, ...
    w_all = pb["fluence_portpy"]
    nV = len(pt.X)
    plan_dose = {m: np.zeros(nV) for m in ("portpy", "lateral", "1D")}
    per_beam = []
    open_cmp = []
    for b in pt.beams:
        t0 = time.time()
        B = pt.beam(b)
        sel = tab[:, 0] == b
        w = np.zeros(len(B["bx"]))
        w[tab[sel, 2].astype(int)] = w_all[sel]
        errs = {"lateral": [], "1D": []}
        opn = {m: np.zeros(len(B["supp"])) for m in ("portpy", "lateral", "1D")}
        for j in range(len(B["bx"])):
            g = pt.geometry(B, j)
            y = B["A"][:, j].astype(np.float64)
            opn["portpy"] += y
            plan_dose["portpy"][B["supp"]] += w[j] * y
            for m, mod in models.items():
                d = depth_values(g["zr"], mod["alpha"]) * kernel_sum(g, mod["theta"], m == "lateral")
                errs[m].append(float(np.linalg.norm(d - y) / np.linalg.norm(y)))
                opn[m] += d
                plan_dose[m][B["supp"]] += w[j] * d
        rho_v = pt.density_at(pt.X[B["supp"]])
        hiz = opn["portpy"] > 0.5 * opn["portpy"].max()
        row = {"beam": b, "gantry": B["gantry"], "held_out": b not in TRAIN_BEAMS, "n_beamlets": len(B["bx"])}
        for m in ("lateral", "1D"):
            row[f"beamlet_nrmse_median_{m}"] = float(np.median(errs[m]))
            row[f"open_field_nrmse_{m}"] = float(np.linalg.norm(opn[m] - opn["portpy"]) / np.linalg.norm(opn["portpy"]))
            for tissue, msk in (("lung", rho_v < 0.5), ("soft", (rho_v > 0.85) & (rho_v < 1.15))):
                mm = hiz & msk
                row[f"open_ratio_{tissue}_{m}"] = float(opn[m][mm].sum() / opn["portpy"][mm].sum()) if mm.any() else None
        per_beam.append(row)
        log(f"  beam {b} (G{B['gantry']:.0f}{', held out' if row['held_out'] else ''}): beamlet NRMSE median "
            f"lateral {row['beamlet_nrmse_median_lateral']:.3f} / 1D {row['beamlet_nrmse_median_1D']:.3f}; "
            f"open field lung ratio {row['open_ratio_lung_lateral']:.3f} / {row['open_ratio_lung_1D']:.3f}, "
            f"soft {row['open_ratio_soft_lateral']:.3f} / {row['open_ratio_soft_1D']:.3f}  ({time.time() - t0:.0f} s)")
        open_cmp.append({m: v for m, v in opn.items()})
        del B

    # ---- plan in Gy (same scale as the Dec 1 analysis)
    gy = {m: v / k * nfx for m, v in plan_dose.items()}
    chk = pb["portpy_full_native"].sum(1)
    log(f"PortPy plan check vs ct_grid_plan: max |diff| {np.abs(gy['portpy'] - chk).max():.4f} Gy")
    # pyRadPlan, sampled at PortPy's voxel centres (trilinear on the CT grid)
    vol = np.zeros(int(np.prod(pb["ct_shape"])), np.float32)
    vol[pb["ct_voxels"]] = pb["pyradplan"].sum(1)
    vol = vol.reshape(tuple(pb["ct_shape"]))
    c = (pt.X - pb["origin"]) / pb["spacing"]
    gy["pyradplan"] = map_coordinates(vol, [c[:, 2], c[:, 1], c[:, 0]], order=1, mode="constant", cval=0.0)

    organs = {}
    for o in ORGANS:
        if o not in pt.organ_vox:
            continue
        v = pt.organ_vox[o]
        met = JUDGE[o]
        ref = dvh(gy["portpy"][v])
        organs[o] = {"metric": met, "n_dose_voxels": int(len(v)), "portpy": ref[met]}
        for m in ("lateral", "1D", "pyradplan"):
            organs[o][m] = dvh(gy[m][v])[met]
            organs[o][f"{m}_minus_portpy"] = organs[o][m] - ref[met]

    lat = portpy_dose_lattice(pt.pdir)
    lut = lat["lut_zyx"]
    spacing = lat["step_xyz"][::-1]

    def on_lattice(d):
        v = np.zeros(lut.shape)
        m = lut >= 0
        v[m] = d[lut[m]]
        return v

    ref = on_lattice(gy["portpy"])
    gam = {}
    for m in ("lateral", "1D", "pyradplan"):
        ev = on_lattice(gy[m])
        gam[m] = {"3pct_3mm": gamma_pass_rate(ref, ev, spacing, 0.03, 3.0)[0],
                  "2pct_2mm": gamma_pass_rate(ref, ev, spacing, 0.02, 2.0)[0]}
    log("plan gamma vs PortPy (on PortPy voxels):", json.dumps(gam))
    log("organ metric, minus PortPy (Gy):")
    for o, r in organs.items():
        log(f"  {o:14s} {r['metric']:5s} PortPy {r['portpy']:6.2f}  lateral {r['lateral_minus_portpy']:+6.2f}  "
            f"1D {r['1D_minus_portpy']:+6.2f}  pyRadPlan {r['pyradplan_minus_portpy']:+6.2f}")

    summary = {"patient": args.patient, "train_beams": list(TRAIN_BEAMS), "n_train_beamlets_per_beam": N_TRAIN_BEAMLETS,
               "models": {m: {"theta": v["theta"], "depth_knots_mm": KNOTS.tolist(), "depth_curve": v["alpha"].tolist(),
                              "train_rel_residual": v["train_rel_residual"]} for m, v in models.items()},
               "per_beam": per_beam, "plan_gamma": gam, "organs": organs,
               "notes": ["Doses in Gy on PortPy's dose voxels, scaled as in the Dec 1 analysis (/k x n_fractions).",
                         "pyRadPlan is sampled at PortPy's voxel centres (trilinear) from its CT-grid dose.",
                         "The plan uses all 7 beams; 4 of them were used in the fit.",
                         "Density outside BODY is set to 0 (couch ignored), HU->density is a generic curve."]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(out / "plan_dose_gy.npz", **{m: v.astype(np.float32) for m, v in gy.items()})
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
