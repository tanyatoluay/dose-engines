"""Compare the pencil-beam and Monte Carlo dose matrices against Eclipse, on the CT grid.

    python scripts/compare_engines.py --pb cache/P.h5 --mc cache/P_pyradmc.h5 \
        --plan path/to/rt_plan_echo_imrt.dcm --out results/engine_comparison/P

Both matrices have the same beamlets (same pyRadPlan stf), so the ECHO plan's MLC fluence
gives one beamlet-intensity vector x that is used for both (rt_agent.dicom.validate):

  1. each matrix is validated on its own grid exactly as before (validate_h5: global
     calibration factor, gamma, per-tissue dose ratio, DVH metrics);
  2. everything is then put on one grid, the CT's (the Monte Carlo dose grid): the Monte
     Carlo dose as computed, the pencil-beam dose trilinearly upsampled from its 5 mm grid,
     Eclipse's RTDOSE trilinearly resampled from its 2.5 x 2.5 x 3 mm grid. Gamma, DVH
     metrics and per-tissue ratios are computed there against the same Eclipse dose, with
     the same structure masks.

Writes comparison.json, comparison.md and figures into --out.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rt_agent.dicom.validate import gamma_pass_rate, validate_h5  # noqa: E402

STRUCTS = ["PTV", "GTV", "CORD", "ESOPHAGUS", "HEART", "LUNGS_NOT_GTV", "BODY"]


def grid_of(h5_path):
    with h5py.File(h5_path, "r") as f:
        g = f["dose_grid"]
        return (np.asarray(g.attrs["origin_xyz_mm"], float), np.asarray(g.attrs["spacing_xyz_mm"], float),
                tuple(int(v) for v in g.attrs["shape_zyx"]))


def resample(dose_zyx, src_grid, dst_grid):
    """Trilinear resampling of a dose cube between two axis-aligned grids (voxel centres)."""
    from scipy.interpolate import RegularGridInterpolator
    (o, s, n), (o2, s2, n2) = src_grid, dst_grid
    axes = [o[k] + s[k] * np.arange(n[2 - k]) for k in (2, 1, 0)]          # z, y, x
    f = RegularGridInterpolator(axes, dose_zyx, bounds_error=False, fill_value=0.0)
    out = np.empty(n2, np.float32)
    gy = o2[1] + s2[1] * np.arange(n2[1])
    gx = o2[0] + s2[0] * np.arange(n2[2])
    Y, X = np.meshgrid(gy, gx, indexing="ij")
    for k in range(n2[0]):                                                   # slice by slice: memory
        z = o2[2] + s2[2] * k
        out[k] = f(np.stack([np.full(Y.size, z), Y.ravel(), X.ravel()], 1)).reshape(n2[1], n2[2])
    return out


def dvh_metrics(d, vox):
    out = {}
    for c in STRUCTS:
        v = vox.get(c)
        if v is None or len(v) == 0:
            continue
        dv = d.ravel()[v]
        m = {"mean": float(dv.mean()), "max": float(dv.max())}
        if c in ("PTV", "GTV"):
            m.update(D98=float(np.percentile(dv, 2)), D95=float(np.percentile(dv, 5)),
                     D50=float(np.percentile(dv, 50)), D2=float(np.percentile(dv, 98)))
        if c == "LUNGS_NOT_GTV":
            m.update(V20=float((dv >= 20).mean() * 100), V5=float((dv >= 5).mean() * 100))
        if c == "CORD":
            m["D0.03cc"] = float(np.sort(dv)[-max(1, int(round(0.03 / vox["_voxel_cc"])))])
        out[c] = {k: round(val, 2) for k, val in m.items()}
    return out


def tissue_ratio(d, ref, hu):
    hi = ref > 0.5 * ref.max()
    out = {}
    for name, sel in [("lung", hu < -500), ("soft_tissue", (hu >= -500) & (hu < 300)), ("bone", hu >= 300)]:
        m = hi & sel
        out[name] = round(float(np.mean(d[m] / ref[m])), 4) if m.any() else None
    return out


def figures(out, ct_grid, hu, ref, doses, vox, smap_masks, rx):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    o, s, n = ct_grid
    ptv = np.zeros(int(np.prod(n)), bool)
    ptv[vox["PTV"]] = True
    ptv = ptv.reshape(n)
    cz, cy, cx = (int(round(v)) for v in np.argwhere(ptv).mean(0))
    names = ["Eclipse (ECHO RTDOSE)"] + list(doses)
    cubes = [ref] + list(doses.values())
    vmax = 1.15 * rx
    from scipy.ndimage import gaussian_filter
    body = np.zeros(int(np.prod(n)), bool); body[vox["BODY"]] = True; body = body.reshape(n)
    sig = (0, 2.0 / s[1], 2.0 / s[0])          # 2 mm in-plane: display only (isodose lines, differences)
    smooth = lambda img2d: gaussian_filter(img2d, sig[1:])
    ext_ax = (o[0] - s[0] / 2, o[0] + (n[2] - .5) * s[0], o[1] + (n[1] - .5) * s[1], o[1] - s[1] / 2)
    ext_co = (o[0] - s[0] / 2, o[0] + (n[2] - .5) * s[0], o[2] - s[2] / 2, o[2] + (n[0] - .5) * s[2])
    fig, axes = plt.subplots(3, len(cubes), figsize=(4.6 * len(cubes), 12.5), facecolor="white")
    for j, (nm, d) in enumerate(zip(names, cubes)):
        for i, (view, img_ct, img_d, ext, org) in enumerate([
                ("axial", hu[cz], d[cz], ext_ax, "upper"),
                ("coronal", hu[:, cy, :], d[:, cy, :], ext_co, "lower")]):
            ax = axes[i, j]
            ax.imshow(img_ct, cmap="gray", vmin=-1000, vmax=400, extent=ext, origin=org)
            bm = body[cz] if view == "axial" else body[:, cy, :]
            ax.imshow(np.ma.masked_where(~bm | (img_d < 0.1 * rx), img_d), cmap="inferno", vmin=0, vmax=vmax,
                      alpha=0.6, extent=ext, origin=org)
            ax.contour(gaussian_filter(img_d, (2.0 / s[1], 2.0 / s[0]) if view == "axial" else (0.7, 2.0 / s[0])),
                       levels=[0.95 * rx], colors="white", linewidths=1, extent=ext, origin=org)
            m = ptv[cz] if view == "axial" else ptv[:, cy, :]
            ax.contour(m.astype(float), levels=[.5], colors="#2a78d6", linewidths=1.2, extent=ext, origin=org)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{nm}\n{view}" if i == 0 else view, fontsize=10)
            if i == 0 and j == 0:
                ax.text(0.01, 0.01, "white: 95% isodose (2 mm smoothed)  blue: PTV", color="white", fontsize=7,
                        transform=ax.transAxes)
        ax = axes[2, j]
        if j == 0:
            for c, col in [("PTV", "#2a78d6"), ("CORD", "#eb6834"), ("ESOPHAGUS", "#1baf7a"),
                           ("HEART", "#e87ba4"), ("LUNGS_NOT_GTV", "#eda100")]:
                if c not in vox or len(vox[c]) == 0:
                    continue
                for dd, ls in zip(cubes, ["-", "--", ":"][:len(cubes)]):
                    v = np.sort(dd.ravel()[vox[c]])[::-1]
                    ax.plot(v, np.arange(1, len(v) + 1) / len(v) * 100, color=col, ls=ls, lw=1.5)
                ax.plot([], [], color=col, label=c)
            for nm2, ls in zip(names, ["-", "--", ":"]):
                ax.plot([], [], color="#444", ls=ls, label=nm2)
            ax.set_xlim(0, 1.15 * rx); ax.set_ylim(0, 102); ax.grid(color="#e6e6e6")
            ax.set_xlabel("dose [Gy]"); ax.set_ylabel("volume [%]"); ax.set_title("DVH (CT grid)", fontsize=10)
            ax.legend(fontsize=7, frameon=False)
        else:
            diff = smooth(d[cz]) - smooth(ref[cz])
            diff = np.ma.masked_where(~body[cz] | (np.abs(diff) < 0.5), diff)
            ax.imshow(hu[cz], cmap="gray", vmin=-1000, vmax=400, extent=ext_ax, origin="upper")
            im = ax.imshow(diff, cmap="RdBu_r", vmin=-8, vmax=8, alpha=0.8, extent=ext_ax, origin="upper")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{names[j].split(' (')[0]} − Eclipse, axial [Gy]\n(2 mm Gaussian, display only)", fontsize=10)
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    p = out / "dose_comparison_ct_grid.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return str(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pb", required=True)
    ap.add_argument("--mc", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-own-grid", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {"pb_h5": a.pb, "mc_h5": a.mc}

    with h5py.File(a.pb) as f1, h5py.File(a.mc) as f2:
        same = (np.array_equal(f1["beamlets/beam_index"][:], f2["beamlets/beam_index"][:]) and
                np.allclose(f1["beamlets/bev_xz_mm"][:], f2["beamlets/bev_xz_mm"][:]))
        res["same_beamlets"] = bool(same)
        res["engines"] = {"pb": f1.attrs["engine"], "mc": f2.attrs["engine"]}
        rx = float(f2.attrs["prescription_gy"])
    if not same:
        sys.exit("the two matrices do not have the same beamlets")

    vals = {}
    for key, h5 in (("pb", a.pb), ("mc", a.mc)):
        t = time.perf_counter()
        v = validate_h5(h5, a.plan)
        vals[key] = v
        print(f"[{key}] own grid: k={v['calibration_gy_per_unit']:.5f}  gamma3/3 {v['gamma_3pct_3mm']:.4f}  "
              f"gamma2/2 {v['gamma_2pct_2mm']:.4f}  ratio {v['dose_ratio_by_tissue']}  "
              f"({time.perf_counter() - t:.0f} s)", flush=True)
        res[f"{key}_own_grid"] = {k: v[k] for k in v if k not in ("dose", "ref")}

    # ---- common grid: the CT grid of the Monte Carlo matrix
    ct_grid, pb_grid = grid_of(a.mc), grid_of(a.pb)
    with h5py.File(a.mc) as f:
        hu = f["dose_grid/hu"][:].astype(np.float32)
        ref = f["reference_dose/dose_gy"][:].astype(np.float32)
        smap = json.loads(f.attrs["structure_map"])
        vox = {c: f[f"structures/{r}/voxels"][:] for c, r in smap.items() if f"structures/{r}" in f}
    vox["_voxel_cc"] = float(np.prod(ct_grid[1])) / 1000.0
    if "LUNGS_NOT_GTV" not in vox and "LUNG_L" in vox and "LUNG_R" in vox:
        v = np.union1d(vox["LUNG_L"], vox["LUNG_R"])
        vox["LUNGS_NOT_GTV"] = np.setdiff1d(v, vox.get("GTV", []))
    mc = vals["mc"]["dose"].astype(np.float32)
    pb = resample(vals["pb"]["dose"].astype(np.float32), pb_grid, ct_grid)
    doses = {"pencil beam (pyRadPlan, 5 mm → CT grid)": pb, "Monte Carlo (pyRadMC, CT grid)": mc}
    spacing_zyx = ct_grid[1][::-1]
    common = {}
    for key, d in (("pb", pb), ("mc", mc)):
        t = time.perf_counter()
        g3, n = gamma_pass_rate(ref, d, spacing_zyx)
        g2, _ = gamma_pass_rate(ref, d, spacing_zyx, dd=0.02, dta_mm=2.0)
        common[key] = {"gamma_3pct_3mm": round(g3, 4), "gamma_2pct_2mm": round(g2, 4), "gamma_points": n,
                       "dose_ratio_by_tissue": tissue_ratio(d, ref, hu), "dvh": dvh_metrics(d, vox)}
        print(f"[{key}] CT grid: gamma3/3 {g3:.4f}  gamma2/2 {g2:.4f}  ({time.perf_counter() - t:.0f} s)", flush=True)
    common["eclipse"] = {"dvh": dvh_metrics(ref, vox)}
    res["ct_grid"] = {"grid": {"origin_xyz_mm": ct_grid[0].tolist(), "spacing_xyz_mm": ct_grid[1].tolist(),
                               "shape_zyx": list(ct_grid[2])}, **common}
    res["figure"] = figures(out, ct_grid, hu, ref, doses, vox, None, rx)
    (out / "comparison.json").write_text(json.dumps(res, indent=1, default=str))

    # ---- markdown summary
    L = ["| | Pencil beam (pyRadPlan) | Monte Carlo (pyRadMC) |", "|---|---|---|"]
    og = lambda k, f: (f"{res['pb_own_grid'][k]:{f}}", f"{res['mc_own_grid'][k]:{f}}")
    L.append("| Dose grid | 5 mm | CT ({:.3g}×{:.3g}×{:.3g} mm) |".format(*ct_grid[1]))
    L.append("| Calibration factor (Gy/MU) | %s | %s |" % og("calibration_gy_per_unit", ".5f"))
    L.append("| Gamma 3%%/3mm, own grid | %s | %s |" % og("gamma_3pct_3mm", ".3f"))
    L.append("| Gamma 2%%/2mm, own grid | %s | %s |" % og("gamma_2pct_2mm", ".3f"))
    L.append(f"| Gamma 3%/3mm, CT grid | {common['pb']['gamma_3pct_3mm']:.3f} | {common['mc']['gamma_3pct_3mm']:.3f} |")
    L.append(f"| Gamma 2%/2mm, CT grid | {common['pb']['gamma_2pct_2mm']:.3f} | {common['mc']['gamma_2pct_2mm']:.3f} |")
    for t in ("lung", "soft_tissue", "bone"):
        L.append(f"| Dose / Eclipse in {t.replace('_', ' ')} (>50% region, CT grid) | "
                 f"{common['pb']['dose_ratio_by_tissue'][t]} | {common['mc']['dose_ratio_by_tissue'][t]} |")
    L += ["", "| Structure | Metric | Eclipse | Pencil beam | Monte Carlo |", "|---|---|---|---|---|"]
    for c, m in common["eclipse"]["dvh"].items():
        for k, v in m.items():
            L.append(f"| {c} | {k} | {v} | {common['pb']['dvh'][c][k]} | {common['mc']['dvh'][c][k]} |")
    (out / "comparison.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
