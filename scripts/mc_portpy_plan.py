"""Monte Carlo (pyRadMC) dose of Dec 8's plan on PortPy's own beamlets, on the CT voxels, for a
comparison with PortPy's Eclipse (AAA) influence matrix.

Same inputs as Dec 8 ("Matrad improved", results/ct_grid/<patient>/plan_lattice/per_beam.npz):
  - PortPy's beamlet table (beam, gantry, local id, x, y, width 2.5 mm, height 5 mm at the isocentre)
    and the plan's beamlet weights (fluence_portpy), BEV axis signs (1, 1);
  - the comparison voxels: the DICOM CT voxels inside PortPy's calculation box (ct_voxels);
  - beams and isocentre from the RTPLAN of the DICOM export.
Each PortPy beamlet is one Monte Carlo aperture of exactly its size (2.5 x 5 mm, no splitting):
focal spot at SAD 1000 mm, aperture centre iso + R (x, 0, y), edges along the rotated BEV x / y axes.

Per beam two runs, each sampling beamlets in proportion to their weight (no matrix stored):
  open : every beamlet weight 1  -> calibration k_MC against PortPy's open fields (as Dec 8's k)
  plan : the plan's weights      -> plan dose
Transport on the whole CT (HU outside BODY = air, as Dec 8's "couch densities ignored"), every voxel
water at its CT mass density; dose scored on the CT voxels of PortPy's box. Research use only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


class WeightedApertureSource:
    """Divergent 6 MV fan through many rectangular apertures, each history's aperture chosen with
    probability w_i / sum(w): dose per history x sum(w) = sum_i w_i x (dose of aperture i per history)."""

    def __new__(cls, *a, **k):
        from pyradmc.geometry.source import Source

        class _S(Source):
            def __init__(self, spectrum, focal, centres, u, v, wu, wv, weights):
                self.spectrum, self.focal = spectrum, np.asarray(focal, float)
                self.centres = np.asarray(centres, float)
                self.u, self.v = np.asarray(u, float), np.asarray(v, float)
                self.wu, self.wv = float(wu), float(wv)
                w = np.asarray(weights, float)
                self.total = float(w.sum())
                self.cdf = np.cumsum(w) / w.sum()

            @property
            def max_energy(self):
                return self.spectrum.max_energy

            def emit(self, rng_state):
                raise NotImplementedError("Warp host route only (sample_batch)")

            def sample_batch(self, seed, history_offset, n):
                bg = np.random.PCG64(seed)
                bg.advance(5 * history_offset)
                r = np.random.Generator(bg).random((n, 5))
                i = np.minimum(np.searchsorted(self.cdf, r[:, 0], side="right"), len(self.cdf) - 1)
                e = self.spectrum.sample_energies(r[:, 1], r[:, 2])
                tgt = (self.centres[i] + ((r[:, 3] - 0.5) * self.wu)[:, None] * self.u
                       + ((r[:, 4] - 0.5) * self.wv)[:, None] * self.v)
                dvec = tgt - self.focal
                dvec /= np.linalg.norm(dvec, axis=1, keepdims=True)
                f32 = lambda a: np.asarray(a, np.float32)  # noqa: E731
                return {"particle_type": np.ones(n, np.int32), "energy": f32(e),
                        "x": f32(np.full(n, self.focal[0])), "y": f32(np.full(n, self.focal[1])),
                        "z": f32(np.full(n, self.focal[2])), "ux": f32(dvec[:, 0]), "uy": f32(dvec[:, 1]),
                        "uz": f32(dvec[:, 2]), "weight": np.ones(n, np.float32)}
        return _S(*a, **k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))   # the rt_agent repo
    ap.add_argument("--patient", default="Lung_Patient_51")
    ap.add_argument("--code", default=str(Path.home() / "rt_agent_work" / "code"))   # rt_agent with mc_engine.py
    ap.add_argument("--n-open", type=float, default=1e7)
    ap.add_argument("--n-plan", type=float, default=1e8)
    ap.add_argument("--beams", default=None, help="comma list of beam indices (default all)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import warp as wp
    wp.config.quiet = True
    import pydicom
    from pyradmc import ALI_ROGERS_BEAMS, AnalyticCrossSections, WarpEngine, ali_rogers_mv
    from pyradmc.adapters.ct import grid_from_hu
    from pyradmc.scoring.grid import ScoringGrid
    from pyRadPlan.geometry import get_beam_rotation_matrix
    from rt_agent.dicom.importer import parse_rtplan, scan_dicom
    from rt_agent.dicom.mc_engine import _calibration

    root = Path(a.root)
    base = root / "results" / "ct_grid" / a.patient
    out = Path(a.out or base / "plan_mc")
    out.mkdir(parents=True, exist_ok=True)
    pl = np.load(base / "plan_lattice" / "per_beam.npz")
    shape = tuple(int(v) for v in pl["ct_shape"])                 # z, y, x
    origin, spacing = np.asarray(pl["origin"], float), np.asarray(pl["spacing"], float)   # x, y, z (mm)
    sel = pl["ct_voxels"]
    tab, wts, gantry = pl["portpy_beamlets"], pl["fluence_portpy"].astype(float), pl["gantry"]

    # CT (HU) from the DICOM and BODY from the RTSTRUCT, on the same lattice as ct_voxels
    ddir = root / "data" / "dicom" / a.patient
    st = scan_dicom(ddir)
    sl = [pydicom.dcmread(f) for f in st.ct_files]
    sl.sort(key=lambda s: float(s.ImagePositionPatient[2]))
    hu = np.stack([s.pixel_array * float(s.RescaleSlope) + float(s.RescaleIntercept) for s in sl]).astype(np.float32)
    o_dcm = np.array([float(v) for v in sl[0].ImagePositionPatient])
    sp_dcm = np.array([float(sl[0].PixelSpacing[1]), float(sl[0].PixelSpacing[0]),
                       float(sl[1].ImagePositionPatient[2]) - float(sl[0].ImagePositionPatient[2])])
    if hu.shape != shape or np.abs(o_dcm - origin).max() > 0.05 or np.abs(sp_dcm - spacing).max() > 0.01:
        print(f"note: DICOM grid {hu.shape} {o_dcm} {sp_dcm} vs plan file {shape} {origin} {spacing}")
    # the DICOM's own frame is what the beams are anchored in; use it for the geometry
    origin, spacing = o_dcm, sp_dcm
    ct, cst = st.load_ct_cst()
    import SimpleITK as sitk
    names = [v.name for v in cst.vois]
    body_name = next((n for n in names if n.upper() in ("BODY", "EXTERNAL", "SKIN")), None)
    body = sitk.GetArrayFromImage(next(v for v in cst.vois if v.name == body_name).mask).astype(bool)
    if body_name.upper() == "SKIN":            # PortPy's SKIN is a shell: fill it slice by slice
        from scipy.ndimage import binary_fill_holes
        body = np.stack([binary_fill_holes(b) for b in body])
    hu = np.where(body, hu, -1000.0)
    plan = parse_rtplan(st.rtplan_file)
    iso = np.array(plan.beams[0].isocenter_mm, float)
    if not np.allclose(sorted(b.gantry_deg for b in plan.beams), sorted(gantry)):
        raise RuntimeError("RTPLAN gantry angles differ from the plan file")
    print(f"body ROI {body_name}, iso {iso}, beams {list(gantry)}", flush=True)

    # transport grid: CT cropped to BODY (x, y), whole z; engine frame = patient mm / 10
    idx = np.argwhere(body)
    lo, hi = idx.min(0), idx.max(0) + 1
    lo[1:] = np.maximum(lo[1:] - 5, 0)
    hi[1:] = np.minimum(hi[1:] + 5, shape[1:])
    lo[0], hi[0] = 0, shape[0]
    crop = tuple(slice(int(l_), int(h_)) for l_, h_ in zip(lo, hi))
    corner = (origin + np.array([lo[2], lo[1], lo[0]]) * spacing - spacing / 2) / 10.0
    grid = grid_from_hu(np.ascontiguousarray(hu[crop].transpose(2, 1, 0).astype(float)), tuple(spacing / 10),
                        calibration=_calibration("analytic"), origin=tuple(corner))
    del hu
    # scoring grid: bounding box of the comparison voxels
    zyx = np.array(np.unravel_index(sel, shape))
    blo, bhi = zyx.min(1), zyx.max(1) + 1
    bshape_xyz = (int(bhi[2] - blo[2]), int(bhi[1] - blo[1]), int(bhi[0] - blo[0]))
    bcorner = (origin + np.array([blo[2], blo[1], blo[0]]) * spacing - spacing / 2) / 10.0
    sgrid = ScoringGrid.rebin(grid, bshape_xyz, tuple(spacing / 10), tuple(bcorner))
    # position of each comparison voxel in the scoring grid (pyRadMC flat order: x, y, z C-order)
    rel = zyx - blo[:, None]
    flat = (rel[2] * bshape_xyz[1] + rel[1]) * bshape_xyz[2] + rel[0]
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    spec = ali_rogers_mv(ALI_ROGERS_BEAMS["varian-6mv"])
    eng = WarpEngine(grid=grid, cross_sections=xs, device="cpu")
    print(f"transport grid {grid.shape}, scoring box {bshape_xyz}, {len(sel)} comparison voxels", flush=True)

    beams = range(len(gantry)) if a.beams is None else [int(b) for b in a.beams.split(",")]
    for b in beams:
        f = out / f"beam_{b}.npz"
        if f.exists():
            print(f"beam {b}: done already", flush=True)
            continue
        g = float(gantry[b])
        rows = np.flatnonzero(np.abs(tab[:, 1] - g) < 0.5)
        rows = rows[np.argsort(tab[rows, 2])]
        R = np.asarray(get_beam_rotation_matrix(g, 0.0), float)
        centres = (iso + (R @ np.stack([tab[rows, 3], np.zeros(len(rows)), tab[rows, 4]])).T) / 10.0
        focal = (iso + R @ [0.0, -1000.0, 0.0]) / 10.0
        u, v = R @ [1.0, 0, 0], R @ [0, 0, 1.0]
        wu, wv = float(tab[rows[0], 5]) / 10, float(tab[rows[0], 6]) / 10
        res = {}
        for kind, w, n in (("open", np.ones(len(rows)), a.n_open), ("plan", wts[rows], a.n_plan)):
            src = WeightedApertureSource(spec, focal, centres, u, v, wu, wv, w)
            t = time.perf_counter()
            n = int(n) // 10 * 10
            r = eng.run(src, n_histories=n, n_batches=10, seed=1000 * b + (kind == "plan"), scoring_grid=sgrid)
            dose = np.asarray(r.dose).reshape(-1)[flat] * src.total            # MeV/g per unit weight
            sig = np.asarray(r.dose_sigma).reshape(-1)[flat] * src.total
            res[kind], res[kind + "_sigma"] = dose.astype(np.float32), sig.astype(np.float32)
            print(f"beam {b} (G{g:.0f}) {kind}: {n:.2e} histories, {time.perf_counter() - t:.0f} s", flush=True)
        np.savez(f, **res, gantry=g, n_beamlets=len(rows))
    meta = {"patient": a.patient, "iso_mm": iso.tolist(), "body_roi": body_name, "n_open": a.n_open, "n_plan": a.n_plan,
            "spectrum": "Ali-Rogers varian-6mv", "cross_sections": "analytic (water at CT density)",
            "outside_body": "air", "aperture_mm": [float(tab[0, 5]), float(tab[0, 6])], "sad_mm": 1000.0}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
