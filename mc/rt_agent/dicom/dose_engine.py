"""Dose influence (dose deposition) matrix from DICOM with an open-source engine.

Engine: pyRadPlan (Python port of matRad, DKFZ), photon SVD pencil beam with
its generic 6 MV machine. Steps:

  1. CT + contours from DICOM (importer.py)
  2. beam geometry: gantry/couch angles and isocenter from the RTPLAN
  3. steering information: the beamlet (bixel) grid of each beam, covering the targets
  4. dij: dose to every dose-grid voxel per unit intensity of every beamlet
  5. everything written to one H5 file (layout below)

This is a research-grade dose model, not a commissioned clinical engine: the
generic machine data is not your linac and pencil-beam algorithms are known to
be less accurate in lung (low density) than convolution/superposition or Monte
Carlo. Absolute numbers will differ from your TPS; the workflow is the same.

H5 layout (all arrays numpy order (z, y, x) unless noted):
  attrs                         patient_id, source_dir, engine, prescription_gy, n_fractions,
                                bixel_width_mm, settings (JSON), structure_map (JSON), notes
  ct/hu                         CT in HU, CT grid;   attrs origin_xyz_mm, spacing_xyz_mm
  dose_grid/hu                  CT resampled to the dose grid; attrs origin_xyz_mm, spacing_xyz_mm, shape_zyx
  structures/<ROI>/voxels       flat indices (C-order on dose grid) of the ROI voxels
  structures/<ROI>/mask_ct      ROI mask on the CT grid (uint8), for contour display
  dij/{data,indices,indptr}     CSC matrix, shape attrs['shape'] = (n_dose_voxels, n_beamlets),
                                rows = flat dose-grid index, Gy per fraction per unit intensity
                                after normalization (attrs['normalization'])
  beams/{gantry_deg,couch_deg,collimator_deg,isocenter_mm,energy_mv,name}
  beamlets/{beam_index,bev_xz_mm} beam of each beamlet and its position in the
                                isocenter plane (beam's-eye view, mm)
  reference_dose/dose_gy        (if an RTDOSE came with the plan) that dose on the dose grid, Gy
"""
from __future__ import annotations

import datetime
import json
import logging
import os
import time
import warnings
from pathlib import Path

import h5py
import numpy as np

from .importer import (BeamSpec, DicomStudy, canonical_names, default_beams, read_rtdose_on_grid,
                       scan_dicom)

log = logging.getLogger(__name__)

DEFAULTS = {
    "bixel_width_mm": 5.0,
    "dose_grid_mm": [5.0, 5.0, 5.0],
    "arc_spacing_deg": 20.0,
    "machine": "Generic",
    "lateral_cutoff_mm": 100.0,    # pyRadPlan geometric_lateral_cutoff (its default: 50): how far off-axis a
                                   # beamlet deposits dose. Too small loses the scatter tail,
                                   # which adds up over the many beamlets of a large field
                                   # (validated on PortPy lung: 50 -> 100 mm raises gamma
                                   # 3%/3mm by ~7-10 points; matrix ~45% larger).
    "default_n_beams": 7,          # only used without an RTPLAN
    "prescription_gy": None,       # overrides the RTPLAN value if set
    "n_fractions": None,
    "target": "PTV",               # canonical name of the planning target
    "structure_aliases": {},
    # "svdpb": pyRadPlan SVD pencil beam on `dose_grid_mm`.
    # "pyradmc": pyRadMC Monte Carlo on the CT grid (mc_engine.py), same beamlets;
    #            `dose_grid_mm` and `lateral_cutoff_mm` are then not used.
    "engine": "svdpb",
    "mc": {},                      # pyRadMC options, see mc_engine.MC_DEFAULTS
}


def _settings(opts: dict | None) -> dict:
    s = {**DEFAULTS, **(opts or {})}
    s["dose_grid_mm"] = [float(v) for v in s["dose_grid_mm"]]
    if s["engine"] == "pyradmc":
        from .mc_engine import _settings as mc_settings
        s["mc"] = mc_settings(s.get("mc"))
    elif s["engine"] != "svdpb":
        raise ValueError(f"unknown dose engine '{s['engine']}' (use 'svdpb' or 'pyradmc')")
    return s


def cache_name(patient_id: str, opts: dict | None = None) -> str:
    """H5 file name of a patient's dose matrix; engines other than the default get a suffix,
    so the pencil-beam and Monte Carlo matrices of one patient live side by side."""
    engine = (opts or {}).get("engine", DEFAULTS["engine"])
    return f"{patient_id}.h5" if engine == "svdpb" else f"{patient_id}_{engine}.h5"


def compute_and_save(study: DicomStudy, out_h5: str | os.PathLike, opts: dict | None = None,
                     progress=print) -> Path:
    """Run the whole DICOM -> dij pipeline for one study and write the H5 file."""
    from pyRadPlan import PhotonPlan, calc_dose_influence, generate_stf
    import SimpleITK as sitk

    s = _settings(opts)
    out_h5 = Path(out_h5)
    t_all = time.perf_counter()
    notes = list(study.notes)

    progress(f"[1/5] loading CT + RTSTRUCT ({len(study.ct_files)} CT slices)")
    ct, cst = study.load_ct_cst()
    roi_names = [v.name for v in cst.vois]
    smap = canonical_names(roi_names, s["structure_aliases"])
    target = s["target"]
    if target not in smap:
        raise ValueError(f"No target structure '{target}' found. ROIs: {roi_names}. "
                         f"Add an alias in the config (structure_aliases: {{'{target}': ['<your name>']}}).")

    progress("[2/5] reading beams and prescription from RTPLAN")
    plan = study.read_plan(s["arc_spacing_deg"])
    if plan and plan.beams:
        beams = plan.beams
        notes += plan.warnings
    else:
        beams = default_beams(s["default_n_beams"])
        notes.append(f"No usable RTPLAN: using {len(beams)} equi-spaced coplanar beams, "
                     "isocenter at the target center of mass.")
    rx = s["prescription_gy"] or (plan.prescription_gy if plan else None)
    nfx = s["n_fractions"] or (plan.n_fractions if plan else None)
    if rx is None or nfx is None:
        raise ValueError("Prescription dose / number of fractions not in the RTPLAN; set "
                         "'prescription_gy' and 'n_fractions' in the config.")
    if any(abs(b.energy_mv - 6.0) > 0.5 for b in beams):
        notes.append("Plan energy is not 6 MV; pyRadPlan's generic machine is 6 MV and is used for all beams.")
    if any(abs(b.collimator_deg) > 1e-6 for b in beams):
        notes.append("Collimator angles are ignored (square beamlet grid aligned with the gantry axis).")

    # Only the planning target defines where beamlets are placed.
    target_roi = smap[target]
    # pyRadPlan places beamlets over every TARGET VOI, and clinical RTSTRUCTs often type
    # helper ROIs (rings, Lungs_Not_GTV, GTVs) as TARGET. Beamlets covering whole lungs
    # make the matrix ~10x larger, so the beamlet grid and dose calculation see a
    # structure set whose only TARGET is the planning target.
    from pyRadPlan.cst import StructureSet
    other_targets = [v.name for v in cst.vois if v.voi_type == "TARGET" and v.name != target_roi]
    if other_targets:
        notes.append(f"ROIs typed TARGET besides '{target_roi}' ({', '.join(other_targets)}) "
                     "are used for geometry only; beamlets cover the planning target alone.")
    cst_plan = StructureSet(vois=[v for v in cst.vois if v.name not in other_targets],
                            ct_image=ct)

    iso = None
    if all(b.isocenter_mm is not None for b in beams):
        iso = np.array([b.isocenter_mm for b in beams], dtype=float)
    else:
        iso = np.repeat(cst_plan.target_center_of_mass()[None], len(beams), axis=0)
        for b, i in zip(beams, iso):
            b.isocenter_mm = tuple(float(v) for v in i)

    pln = PhotonPlan(machine=s["machine"])
    pln.num_of_fractions = int(nfx)
    pln.prop_stf = {"gantry_angles": [b.gantry_deg for b in beams],
                    "couch_angles": [b.couch_deg for b in beams],
                    "bixel_width": float(s["bixel_width_mm"]),
                    "iso_center": iso.tolist()}
    gx, gy, gz = s["dose_grid_mm"]
    pln.prop_dose_calc = {"dose_grid": {"resolution": {"x": gx, "y": gy, "z": gz}},
                          "geometric_lateral_cutoff": float(s["lateral_cutoff_mm"])}

    progress(f"[3/5] beamlet grid for {len(beams)} beams ({s['bixel_width_mm']} mm beamlets)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stf = generate_stf(ct, cst_plan, pln)
    n_bix = int(stf.total_number_of_bixels)

    if s["engine"] == "pyradmc":
        from .mc_engine import calc_mc_dij
        progress(f"[4/5] dose influence matrix: {n_bix} beamlets, Monte Carlo (pyRadMC) on the CT grid "
                 "(this is the slow step)")
        body_roi = smap.get("BODY")
        if body_roi is None:
            raise ValueError("the Monte Carlo engine needs a BODY/EXTERNAL contour to crop the CT")
        hu_ct = sitk.GetArrayFromImage(ct.cube_hu)
        body_ct = sitk.GetArrayFromImage(next(v for v in cst.vois if v.name == body_roi).mask).astype(bool)
        sp_ct = [ct.resolution[k] for k in "xyz"]
        t0 = time.perf_counter()
        mc = calc_mc_dij(hu_ct, body_ct, np.asarray(ct.origin, float), sp_ct, stf, s["mc"], progress=progress,
                         parts_dir=out_h5.with_suffix(".mc_parts"))
        t_dij = time.perf_counter() - t0
        A = mc["A"]
        A.eliminate_zeros()
        crop, shape_zyx = mc["crop"], tuple(int(v) for v in mc["shape_zyx"])
        dg_origin, dg_spacing = np.asarray(mc["origin_xyz_mm"], float), list(mc["spacing_xyz_mm"])
        dg_hu = hu_ct[crop].astype(np.int16)
        # structures on the dose grid = the CT masks, cropped (dose grid is the CT lattice)
        vox = {v.name: np.flatnonzero(sitk.GetArrayFromImage(v.mask)[crop].ravel()).astype(np.int64)
               for v in cst.vois}
        beam_index, ray_index, bev = mc["beam_index"], mc["ray_index"], mc["bev_xz_mm"]
        engine_str = mc["engine"]
        notes.append(f"Monte Carlo dose grid = CT voxels cropped to BODY "
                     f"({shape_zyx[2]}x{shape_zyx[1]}x{shape_zyx[0]}); beam times {mc['beam_times_s']} s.")
        if s["mc"]["cross_sections"] == "analytic":
            notes.append("Monte Carlo materials: water at CT mass density (analytic cross sections).")
        if s["mc"]["outside_body"] == "air":
            notes.append("Monte Carlo: HU outside BODY set to air (couch removed).")
    else:
        progress(f"[4/5] dose influence matrix: {n_bix} beamlets, {gx}x{gy}x{gz} mm dose grid "
                 "(pyRadPlan SVD pencil beam; this is the slow step)")
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dij = calc_dose_influence(ct, cst_plan, stf, pln)
        t_dij = time.perf_counter() - t0
        A = dij.physical_dose.flat[0].tocsc().astype(np.float32)
        A.eliminate_zeros()

        grid = dij.dose_grid
        dims_xyz = tuple(int(v) for v in grid.dimensions)
        shape_zyx = dims_xyz[::-1]
        if A.shape[0] != int(np.prod(dims_xyz)):
            raise RuntimeError(f"dij rows {A.shape[0]} != dose grid voxels {np.prod(dims_xyz)}")
        ctd = ct.resample_to_grid(grid)
        cstd = cst.resample_on_new_ct(ctd)
        vox = {v.name: np.asarray(v.indices_numpy, dtype=np.int64) for v in cstd.vois}
        dg_origin, dg_spacing = np.asarray(grid.origin, float), [grid.resolution[k] for k in "xyz"]
        dg_hu = sitk.GetArrayFromImage(ctd.cube_hu).astype(np.int16)
        beam_index = np.asarray(dij.beam_num, dtype=np.int32)
        ray_index = np.asarray(dij.ray_num, dtype=np.int32)
        bev = np.zeros((n_bix, 2), dtype=np.float32)
        for j in range(n_bix):
            r = stf.beams[beam_index[j]].rays[ray_index[j]]
            p = np.asarray(r.ray_pos_bev, dtype=float)
            bev[j] = (p[0], p[2])
        import pyRadPlan
        engine_str = (f"pyRadPlan {getattr(pyRadPlan, '__version__', '?')} photon SVD pencil beam, "
                      f"machine '{s['machine']}'")

    # Normalize so that a uniform unit intensity gives the per-fraction prescription
    # as mean target dose. Intensities then have a magnitude comparable to PortPy's,
    # which keeps the smoothness weight meaningful.
    tgt_vox = vox[target_roi]
    mean_tgt = float(np.asarray(A @ np.ones(n_bix, np.float32)).ravel()[tgt_vox].mean())   # no row slicing of a huge CSC
    norm = (rx / nfx) / mean_tgt
    A = A.astype(np.float32, copy=False)
    A.data *= np.float32(norm)          # in place: a CT-grid Monte Carlo matrix is large

    progress(f"[5/5] writing {out_h5}")
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_h5.with_suffix(".h5.part")
    with h5py.File(tmp, "w") as f:
        f.attrs.update({
            "format": "rt_agent_dicom_dij_v1",
            "patient_id": study.patient_id,
            "source_dir": str(Path(study.root).resolve()),
            "rtplan_file": str(study.rtplan_file or ""),
            "rtstruct_file": str(study.rtstruct_file or ""),
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "engine": engine_str,
            "prescription_gy": float(rx), "n_fractions": int(nfx),
            "bixel_width_mm": float(s["bixel_width_mm"]),
            "settings": json.dumps(s),
            "structure_map": json.dumps(smap),
            "target_roi": target_roi,
            "notes": json.dumps(notes),
            "dij_time_s": round(t_dij, 1),
        })
        g = f.create_group("ct")
        g.create_dataset("hu", data=sitk.GetArrayFromImage(ct.cube_hu).astype(np.int16), compression="gzip")
        g.attrs["origin_xyz_mm"] = np.asarray(ct.origin, float)
        g.attrs["spacing_xyz_mm"] = [ct.resolution[k] for k in "xyz"]
        g = f.create_group("dose_grid")
        g.create_dataset("hu", data=dg_hu, compression="gzip")
        g.attrs["origin_xyz_mm"] = dg_origin
        g.attrs["spacing_xyz_mm"] = dg_spacing
        g.attrs["shape_zyx"] = shape_zyx
        gs = f.create_group("structures")
        for v in cst.vois:
            sg = gs.create_group(v.name)
            sg.attrs["voi_type"] = str(v.voi_type)
            sg.create_dataset("voxels", data=vox[v.name].astype(np.int32), compression="gzip")
            sg.create_dataset("mask_ct", data=sitk.GetArrayFromImage(v.mask).astype(np.uint8),
                              compression="gzip")
        gd = f.create_group("dij")
        gd.create_dataset("data", data=A.data, compression="gzip", compression_opts=1)
        gd.create_dataset("indices", data=A.indices.astype(np.int32, copy=False), compression="gzip",
                          compression_opts=1)
        gd.create_dataset("indptr", data=A.indptr.astype(np.int64))
        gd.attrs["shape"] = A.shape
        gd.attrs["normalization"] = norm
        gd.attrs["units"] = "Gy per fraction per unit beamlet intensity"
        gb = f.create_group("beams")
        gb.create_dataset("gantry_deg", data=[b.gantry_deg for b in beams])
        gb.create_dataset("couch_deg", data=[b.couch_deg for b in beams])
        gb.create_dataset("collimator_deg", data=[b.collimator_deg for b in beams])
        gb.create_dataset("isocenter_mm", data=iso)
        gb.create_dataset("energy_mv", data=[b.energy_mv for b in beams])
        gb.create_dataset("name", data=np.array([b.name for b in beams], dtype=h5py.string_dtype()))
        if study.rtdose_file:
            try:
                ref = read_rtdose_on_grid(study.rtdose_file, dg_origin, dg_spacing, shape_zyx)
                gr = f.create_group("reference_dose")
                gr.create_dataset("dose_gy", data=ref, compression="gzip")
                gr.attrs["source"] = str(study.rtdose_file)
                progress(f"  reference dose from {Path(study.rtdose_file).name}: max {ref.max():.1f} Gy")
            except Exception as exc:  # a broken RTDOSE should not stop planning
                notes.append(f"RTDOSE {Path(study.rtdose_file).name} not imported: {exc!r}")
                f.attrs["notes"] = json.dumps(notes)
        gl = f.create_group("beamlets")
        gl.create_dataset("beam_index", data=beam_index)
        gl.create_dataset("bev_xz_mm", data=bev)
    os.replace(tmp, out_h5)
    progress(f"done in {time.perf_counter() - t_all:.0f} s (dose calculation {t_dij:.0f} s): "
             f"{A.shape[0]} voxels x {A.shape[1]} beamlets, {A.nnz / 1e6:.1f} M nonzeros")
    for n in notes:
        progress(f"  note: {n}")
    return out_h5


def prepare_patient(dicom_dir: str | os.PathLike, out_h5: str | os.PathLike,
                    opts: dict | None = None, force: bool = False, progress=print) -> Path:
    """Return the H5 for `dicom_dir`, computing it only if missing or settings changed."""
    out_h5 = Path(out_h5)
    s = _settings(opts)
    if out_h5.exists() and not force:
        try:
            with h5py.File(out_h5, "r") as f:
                same_src = f.attrs.get("source_dir") == str(Path(dicom_dir).resolve())
                same_set = json.loads(f.attrs.get("settings", "{}")) == json.loads(json.dumps(s))
            if same_src and same_set:
                progress(f"using cached dose influence matrix {out_h5}")
                return out_h5
            progress("cached H5 was made from another folder or with other settings; recomputing")
        except OSError:
            progress("cached H5 unreadable; recomputing")
    study = scan_dicom(dicom_dir)
    return compute_and_save(study, out_h5, s, progress=progress)


__all__ = ["compute_and_save", "prepare_patient", "DEFAULTS", "BeamSpec"]
