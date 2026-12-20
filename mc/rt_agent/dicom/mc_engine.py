"""Monte Carlo dose influence matrix with pyRadMC, on the CT grid, with pyRadPlan's beamlets.

The pencil-beam path (dose_engine.py) and this one share everything up to the beamlet
grid: same CT and contours, same RTPLAN beams and isocentre, same pyRadPlan steering
information (stf). Every stf ray becomes one Monte Carlo beamlet:

    focal spot      = isocentre + beam.source_point          (SAD from the stf, 1000 mm)
    aperture centre = isocentre + ray.ray_pos                (isocentre plane)
    aperture        = bixel_width x bixel_width square, edges along the beam's-eye-view
                      x and z axes rotated into the patient frame (pyRadPlan's rotation)

so column j of this matrix and column j of the pencil-beam matrix are the same beamlet
(same beam, same position, same order). The photon spectrum is a 6 MV Ali-Rogers fit
(Varian), the transport is pyRadMC's condensed-history photon/electron Monte Carlo on
the Warp backend.

Dose grid: the CT's own voxel lattice (e.g. 0.977 x 0.977 x 3 mm), cropped to the BODY
contour's bounding box. Transport runs on the same cropped CT.

Materials: with the analytic cross sections every voxel is water at its CT mass density
(HU -> density ramp below); with compiled EPICS tables (`cross_sections: <path .npz>`)
voxels get the default HU -> material bins (air / lung / adipose / water / bone).

Units: columns come out of pyRadMC in MeV/g per emitted history of that beamlet. All
beamlets have the same aperture, so "one history" is the same fluence for every column
and the columns are mutually consistent; the absolute scale is set afterwards by the
same normalization the pencil-beam path uses (uniform unit intensity -> per-fraction
prescription as mean target dose).
"""
from __future__ import annotations

import os
import time

import numpy as np
import scipy.sparse as sp

MC_DEFAULTS = {
    "n_histories_per_beamlet": 100_000,
    "n_batches": 10,
    "seed": 20261212,
    # Entries below truncation x the column max. "hard" (pyRadMC's release default) drops them,
    # which on a CT-grid lung plan removed ~20 % of every beamlet's integral dose (the whole
    # low-dose bath). "stochastic" (Russian roulette: keep with probability v / threshold, at
    # the threshold) is unbiased; it needs pyRadMC's feat/dij-stochastic-truncation branch.
    "truncation": 5.0e-3,
    "truncation_mode": "stochastic",
    "beam": "varian-6mv",          # Ali-Rogers spectrum (pyradmc.ALI_ROGERS_BEAMS)
    "cross_sections": "analytic",  # or path to an EPICS .npz from pyradmc.data.tabulated.build
    "outside_body": "air",         # "air": HU outside BODY set to -1000 (removes couch); "keep"
    "crop_margin_mm": 10.0,        # margin around the BODY bounding box (x, y)
    "device": "cpu",
    "beamlet_group_size": None,    # None: sized from available memory
    "memory_fraction": 0.2,        # of physical RAM for pyRadMC's dense group buffers (CT + masks need the rest)
}


def _settings(opts: dict | None) -> dict:
    return {**MC_DEFAULTS, **(opts or {})}


def _physical_memory_bytes() -> int:
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return 8 * 2**30


def _calibration(xs_mode: str):
    from pyradmc import WATER
    from pyradmc.adapters.ct import DEFAULT_CALIBRATION, HounsfieldCalibration
    if xs_mode == "analytic":   # water at CT density: one material, density ramp unchanged
        return HounsfieldCalibration(DEFAULT_CALIBRATION.density_hu, DEFAULT_CALIBRATION.density_values,
                                     (), (WATER,))
    return DEFAULT_CALIBRATION


def body_crop(body_zyx: np.ndarray, spacing_xyz_mm, margin_mm: float) -> tuple[slice, slice, slice]:
    """Crop (z, y, x slices) of the CT to the BODY bounding box plus a margin in x and y.
    All slices are kept in z, so the dose covers the whole scan length like the RTDOSE."""
    idx = np.argwhere(body_zyx)
    lo, hi = idx.min(0), idx.max(0) + 1
    mx, my = (int(np.ceil(margin_mm / spacing_xyz_mm[k])) for k in (0, 1))
    nz, ny, nx = body_zyx.shape
    return (slice(0, nz), slice(max(lo[1] - my, 0), min(hi[1] + my, ny)),
            slice(max(lo[2] - mx, 0), min(hi[2] + mx, nx)))


def calc_mc_dij(hu_zyx: np.ndarray, body_zyx: np.ndarray, ct_origin_xyz_mm, ct_spacing_xyz_mm, stf,
                opts: dict | None = None, progress=print, parts_dir=None) -> dict:
    """Monte Carlo Dij for every ray of a pyRadPlan stf.

    hu_zyx, body_zyx: CT (HU) and BODY mask on the CT grid, numpy (z, y, x).
    ct_origin_xyz_mm: centre of CT voxel (0, 0, 0) in patient coordinates (DICOM / pyRadPlan
    world frame, the frame of the stf's isocentre); ct_spacing_xyz_mm: voxel size.

    parts_dir: if given, each finished beam's columns are saved there (beam_<b>.npz) and
    beams already saved with the same settings are loaded instead of recomputed, so an
    interrupted run resumes where it stopped.

    Returns dict(A=csc float32 (n_dose_voxels x n_beamlets), rows = flat C-order index on the
    cropped CT grid (z, y, x); crop, shape_zyx, origin_xyz_mm (voxel centres), spacing_xyz_mm,
    beam_index, ray_index, bev_xz_mm, settings, provenance, timing).
    """
    import warp as wp
    from pyradmc import ALI_ROGERS_BEAMS, AnalyticCrossSections, SpectralBeamletSource, WarpEngine, ali_rogers_mv
    from pyradmc.adapters.ct import grid_from_hu
    from pyRadPlan.geometry import get_beam_rotation_matrix

    wp.config.quiet = True
    s = _settings(opts)
    if s["truncation_mode"] != "hard":
        import inspect
        if "truncation_mode" not in inspect.signature(WarpEngine.run_dij).parameters:
            raise RuntimeError("this pyRadMC has no stochastic Dij truncation; install its "
                               "feat/dij-stochastic-truncation branch or set mc.truncation_mode = 'hard'")
    sp_mm = np.asarray(ct_spacing_xyz_mm, float)
    o_mm = np.asarray(ct_origin_xyz_mm, float)

    crop = body_crop(body_zyx, sp_mm, s["crop_margin_mm"])
    hu = np.asarray(hu_zyx[crop], dtype=np.float64)
    if s["outside_body"] == "air":
        hu = np.where(body_zyx[crop], hu, -1000.0)
    shape_zyx = hu.shape
    first = np.array([crop[2].start, crop[1].start, crop[0].start], float)   # x, y, z index
    origin_mm = o_mm + first * sp_mm                                          # voxel centre
    corner_cm = (origin_mm - sp_mm / 2) / 10.0
    grid = grid_from_hu(np.ascontiguousarray(hu.transpose(2, 1, 0)), tuple(sp_mm / 10.0),
                        calibration=_calibration(s["cross_sections"]), origin=tuple(corner_cm))
    if s["cross_sections"] == "analytic":
        xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    else:
        from pyradmc import TabulatedCrossSections
        from pyradmc.data.tabulated.format import load_tables
        xs = TabulatedCrossSections(load_tables(s["cross_sections"]),
                                    geometry_densities=grid.max_density_by_material())
    spectrum = ali_rogers_mv(ALI_ROGERS_BEAMS[s["beam"]])
    engine = WarpEngine(grid=grid, cross_sections=xs, device=s["device"])

    nz, ny, nx = shape_zyx
    n_vox = nz * ny * nx
    group = s["beamlet_group_size"] or max(
        1, min(64, int(s["memory_fraction"] * _physical_memory_bytes() / (24 * n_vox))))
    # pyRadMC rows: scoring grid flattened C-order over (x, y, z). Ours: C-order over (z, y, x).
    perm = np.arange(n_vox, dtype=np.int64).reshape(nz, ny, nx).transpose(2, 1, 0).ravel()

    n_total = int(stf.total_number_of_bixels)
    progress(f"  MC grid {nx}x{ny}x{nz} = {n_vox / 1e6:.1f} M voxels "
             f"({sp_mm[0]:.3g}x{sp_mm[1]:.3g}x{sp_mm[2]:.3g} mm), {n_total} beamlets x "
             f"{s['n_histories_per_beamlet']:,} histories, beamlet group {group}")
    import json
    from pathlib import Path
    key = json.dumps({k: s[k] for k in ("n_histories_per_beamlet", "n_batches", "seed", "truncation",
                                        "truncation_mode", "beam",
                                        "cross_sections", "outside_body", "crop_margin_mm")}, sort_keys=True)
    if parts_dir is not None:
        parts_dir = Path(parts_dir)
        parts_dir.mkdir(parents=True, exist_ok=True)
    cols, beam_index, ray_index, bev, timing = [], [], [], [], []
    done = 0
    t_all = time.perf_counter()
    for b, beam in enumerate(stf.beams):
        R = np.asarray(get_beam_rotation_matrix(float(beam.gantry_angle), float(beam.couch_angle)), float)
        iso = np.asarray(beam.iso_center, float)
        focal = (iso + np.asarray(beam.source_point, float)) / 10.0
        centres = [tuple((iso + np.asarray(r.ray_pos, float)) / 10.0) for r in beam.rays]
        w = float(beam.bixel_width) / 10.0
        part = parts_dir / f"beam_{b}.npz" if parts_dir is not None else None
        A_b = None
        t0 = time.perf_counter()
        if part is not None and part.exists():
            z = np.load(part)
            if str(z["key"]) == key and tuple(z["shape"]) == (n_vox, len(centres)):
                A_b = sp.csc_matrix((z["data"], z["indices"], z["indptr"]), shape=(n_vox, len(centres)))
                computed_s = float(z["seconds"]) if "seconds" in z else None
        resumed = A_b is not None
        if not resumed:
            computed_s = None
        if A_b is None:
            src = SpectralBeamletSource(spectrum, tuple(focal), centres, w, w,
                                        u_axis=tuple(R @ [1.0, 0.0, 0.0]), v_axis=tuple(R @ [0.0, 0.0, 1.0]))
            dij = engine.run_dij(src, n_histories_per_beamlet=int(s["n_histories_per_beamlet"]),
                                 n_batches=int(s["n_batches"]), seed=int(s["seed"]) + b,
                                 truncation=float(s["truncation"]), beamlet_group_size=group,
                                 **({"truncation_mode": s["truncation_mode"]}
                                    if s["truncation_mode"] != "hard" else {}))
            A_b = sp.csc_matrix(dij.dose_csc())
            del dij
            A_b = sp.csc_matrix((A_b.data.astype(np.float32), perm[A_b.indices].astype(np.int32), A_b.indptr),
                                shape=(n_vox, len(centres)))
            A_b.sort_indices()
            if part is not None:
                tmp = part.with_suffix(".part.npz")
                np.savez(tmp, data=A_b.data, indices=A_b.indices, indptr=A_b.indptr,
                         shape=np.array(A_b.shape), key=key, seconds=time.perf_counter() - t0)
                os.replace(tmp, part)
        nnz_b = A_b.nnz
        cols.append(A_b if part is None else (part, nnz_b, len(centres)))   # on disk: keep memory free
        dt = time.perf_counter() - t0
        timing.append(round(computed_s if resumed and computed_s else dt, 1))
        done += len(centres)
        for j, r in enumerate(beam.rays):
            beam_index.append(b)
            ray_index.append(j)
            bev.append((float(r.ray_pos_bev[0]), float(r.ray_pos_bev[2])))
        el = time.perf_counter() - t_all
        progress(f"  beam {b + 1}/{len(stf.beams)} (gantry {float(beam.gantry_angle):.0f}): {len(centres)} beamlets, "
                 f"{nnz_b / 1e6:.1f} M nonzeros, {dt:.0f} s" + (" (resumed from disk)" if resumed else "")
                 + f"  [{done}/{n_total}]")
    del A_b, engine, grid, xs
    import gc
    gc.collect()
    A = _assemble(cols, n_vox)
    del cols
    return {"A": A, "crop": crop, "shape_zyx": shape_zyx, "origin_xyz_mm": origin_mm,
            "spacing_xyz_mm": sp_mm, "beam_index": np.asarray(beam_index, np.int32),
            "ray_index": np.asarray(ray_index, np.int32), "bev_xz_mm": np.asarray(bev, np.float32),
            "settings": s, "beam_times_s": timing, "group": group,
            "engine": f"pyRadMC {__import__('pyradmc').__version__} Warp/{s['device']} Monte Carlo, "
                      f"{s['beam']} spectrum, {s['cross_sections']} cross sections, "
                      f"{s['n_histories_per_beamlet']} histories/beamlet"}


def _assemble(cols, n_vox: int) -> sp.csc_matrix:
    """One CSC matrix from per-beam blocks (in memory, or (npz path, nnz, n_cols) on disk),
    filled into preallocated arrays one beam at a time, so the peak is ~ the final matrix."""
    nnz = sum(c.nnz if sp.issparse(c) else c[1] for c in cols)
    ncol = sum(c.shape[1] if sp.issparse(c) else c[2] for c in cols)
    data = np.empty(nnz, np.float32)
    indices = np.empty(nnz, np.int32)
    indptr = np.zeros(ncol + 1, np.int64)
    pos, col = 0, 0
    for k, c in enumerate(cols):
        if sp.issparse(c):
            d, i, p = c.data, c.indices, c.indptr
        else:
            z = np.load(c[0])
            d, i, p = z["data"], z["indices"], z["indptr"]
        n_b = len(p) - 1
        data[pos:pos + len(d)] = d
        indices[pos:pos + len(d)] = i
        indptr[col + 1:col + n_b + 1] = pos + p[1:]
        pos += len(d)
        col += n_b
        cols[k] = None
        del d, i, p
    return sp.csc_matrix((data, indices, indptr), shape=(n_vox, ncol))


__all__ = ["MC_DEFAULTS", "calc_mc_dij", "body_crop"]
