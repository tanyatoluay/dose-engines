"""Check that pyRadPlan rays placed on PortPy's beamlet lattice line up with PortPy's beamlets.

    .venv/bin/python scripts/lattice_alignment_check.py --patient Lung_Patient_51 --beam 180

One beam, a lopsided fluence (an L: full weight where PortPy x > 0 or y > 0, nothing in the
x < 0, y < 0 quadrant), so a wrong axis sign or a lateral offset shows up. The same PortPy beamlet
weights go through PortPy's inf_matrix_full and through pyRadPlan with its rays on PortPy's lattice
(rt_agent.dicom.ct_grid.portpy_lattice_stf), for every BEV axis sign and for the lattice shifted by
half a beamlet in x or y. Doses are compared on the DICOM CT voxels within +-z_mm of the
isocentre: relative RMS after one fitted scale (voxels above 20 % of max) and gamma 3%/3mm.
The configuration with the lowest RMS is the geometry to use. Research use only.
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
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import compare_dose_matrices as C  # noqa: E402
from rt_agent.dicom.ct_grid import (PyRadPlanCTGrid, crop_box, dicom_ct_geometry,  # noqa: E402
                                    portpy_lattice_stf, portpy_on_dicom_grid, to_volume)
from rt_agent.dicom.validate import gamma_pass_rate  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", default="Lung_Patient_51")
    ap.add_argument("--beam", type=float, default=180.0, help="gantry angle")
    ap.add_argument("--z-mm", type=float, default=15.0, help="half-height of the slab of CT slices compared")
    ap.add_argument("--attenuation-m", type=float, default=C.ATTENUATION_M)
    ap.add_argument("--out", default=None, help="default: results/ct_grid/<patient>/lattice_check_G<beam>.json")
    a = ap.parse_args()
    P = a.patient
    pdir, ddir, mdir = ROOT / "data" / "data" / P, ROOT / "data" / "dicom" / P, ROOT / "data" / "matrices" / P
    with h5py.File(mdir / "A_portpy.h5") as f:
        names = ["beam_id", "gantry_deg", "local_id", "x_mm", "y_mm", "width_mm", "height_mm"]
        tab = np.column_stack([f[f"beamlets/{n}"][:] for n in names])
    with h5py.File(mdir / "A_pyradplan_couch_ignored.h5") as h:
        opts = json.loads(h.attrs["settings"])

    geom = dicom_ct_geometry(ddir)
    cm = portpy_on_dicom_grid(pdir, geom)
    sel_all, W, shape = cm["ct_voxels"], cm["W"], cm["shape_zyx"]
    fwd = PyRadPlanCTGrid(ddir, opts, sel_all[:1], ignore_outside_densities=True,
                          progress=lambda m: None, attenuation_m=a.attenuation_m or None)
    b = int(np.argmin(np.abs(np.asarray(fwd.gantry) - a.beam)))
    iso_z = float(np.asarray(fwd.stf.beams[b].iso_center)[2])
    kz = np.unravel_index(sel_all, shape)[0]
    zmm = geom["origin_xyz"][2] + kz * geom["spacing_xyz"][2]
    m_slab = np.abs(zmm - iso_z) <= a.z_mm
    sel, Wsel = sel_all[m_slab], W[m_slab]
    fwd.ct_voxels = sel
    fwd.pln.prop_dose_calc = {**fwd.pln.prop_dose_calc, "voxel_sub_ix": sel}

    rows = np.flatnonzero(np.abs(tab[:, 1] - fwd.gantry[b]) < 0.5)
    rows = rows[np.argsort(tab[rows, 2])]                       # beam-local order
    x, y = tab[rows, 3], tab[rows, 4]
    w = ((x > 0) | (y > 0)).astype(float)                       # an L: the x<0, y<0 quadrant is closed
    d_pp = np.asarray(Wsel @ C.full_matrix_dose(pdir, int(tab[rows[0], 0]), w)).ravel()

    box, inner = crop_box(sel, shape)
    bshape = tuple(s_.stop - s_.start for s_ in box)
    sp_zyx = np.asarray(geom["spacing_xyz"], float)[::-1]
    ref = to_volume(d_pp, inner, bshape, fill=0.0)
    m = d_pp > 0.2 * d_pp.max()
    base = fwd.stf
    configs = [((fx, fy), (0.0, 0.0)) for fx in (1, -1) for fy in (1, -1)]
    results = []

    def run(flip, shift):
        fwd.stf, fwd.ray_owner = portpy_lattice_stf(base, tab, flip, shift)
        fwd.n_per_beam = [int(o.max()) + 1 for o in fwd.ray_owner]
        t = time.perf_counter()
        d = fwd.beam_dose(b, w).astype(float)
        k = float((d[m] * d_pp[m]).sum() / (d[m] ** 2).sum())
        rms = float(np.sqrt(((k * d[m] - d_pp[m]) ** 2).mean()) / d_pp.max())
        g, _ = gamma_pass_rate(ref, to_volume(k * d, inner, bshape, fill=0.0), sp_zyx)
        r = {"flip": list(flip), "shift_mm": list(shift), "scale": round(k, 4), "relative_rms": round(rms, 4),
             "gamma_3pct_3mm": round(float(g), 4), "seconds": round(time.perf_counter() - t)}
        print(json.dumps(r), flush=True)
        results.append(r)

    print(f"{P}, gantry {fwd.gantry[b]:.0f}: {len(sel)} CT voxels within +-{a.z_mm} mm of the isocentre, "
          f"{int(w.sum())} of {len(w)} beamlets open", flush=True)
    for flip, shift in configs:
        run(flip, shift)
    best = tuple(min(results, key=lambda r: r["relative_rms"])["flip"])
    for shift in [(-1.25, 0.0), (1.25, 0.0), (0.0, -1.25), (0.0, 1.25), (-2.5, 0.0), (2.5, 0.0)]:
        run(best, shift)
    out = Path(a.out or ROOT / "results" / "ct_grid" / P / f"lattice_check_G{fwd.gantry[b]:.0f}.json")
    out.write_text(json.dumps({"patient": P, "gantry": fwd.gantry[b], "n_voxels": int(len(sel)),
                               "z_half_height_mm": a.z_mm, "fluence": "L shape: x>0 or y>0 open (PortPy BEV)",
                               "results": results}, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
