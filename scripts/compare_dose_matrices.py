"""Build both dose influence matrices for one patient and compare them.

    python scripts/compare_dose_matrices.py --patient Lung_Patient_101

1. PortPy: the per-beam files data/data/<patient>/Beams/Beam_<id>_Data.h5 (Eclipse-derived)
   are stacked into ONE sparse matrix A_portpy (dose voxels x all beamlets) and saved with
   its beamlet table and voxel geometry. The sparse files are also checked against each
   beam's dense `inf_matrix_full` (same entries above PortPy's truncation tolerance, and how
   much dose that truncation drops).
2. pyRadPlan (matRad, Python): A_pyradplan is computed from the patient's DICOM (CT +
   RTSTRUCT + RTPLAN) with the same settings the DICOM backend uses (config/dicom_lung.json).
3. Comparison. The two matrices have different beamlets (PortPy 2.5 x 5 mm, pyRadPlan
   5 x 5 mm) and different dose grids, so they are compared through the dose they give for
   the SAME field: per beam, unit fluence over the overlap of both beamlet footprints (each
   beamlet weighted by its area inside the overlap); the PortPy side uses the untruncated
   inf_matrix_full (the sparse files drop entries below a tolerance). One global scale
   factor is fitted (pyRadPlan's generic machine is not calibrated to Eclipse units), and we
   report per-beam scale, gamma, the ratio by tissue type, depth-dose and DVH metrics.

   Voxels: both doses on the SAME voxels, the DICOM CT voxels (0.98 x 0.98 x 3 mm) inside
   PortPy's dose voxels. The DICOM is the reference frame: PortPy's 2.93 x 2.93 x 3 mm dose is
   interpolated (trilinear) at each CT voxel centre from its dose-voxel centres, by physical
   position (not by voxel index: PortPy's CT_MetaData rounds the pixel spacing, see
   ct_grid.portpy_on_dicom_grid); pyRadPlan's dose is
   computed on the CT grid itself, beam by beam, with its forward calculation
   (rt_agent/dicom/ct_grid.py). Organs: PortPy's own masks. Corrections (on by default, see
   ct_grid.py): pyRadPlan attenuation 0.0049 /mm, pyRadPlan counted only where PortPy has dose,
   densities outside the contours (couch) ignored.

Requires a DICOM export of the same patient in data/dicom/<patient> (scripts/make_test_dicom.py
writes one from the PortPy data, so CT, contours, beams and isocenter are identical).
Research use only.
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rt_agent.dicom.validate import gamma_pass_rate  # noqa: E402

ATTENUATION_M = 0.0049     # /mm, pyRadPlan kernel attenuation fitted to PortPy's depth dose (Lung_Patient_3)


# ------------------------------------------------------------------ 1. PortPy matrix
def build_portpy_matrix(pdir: Path, out_h5: Path, check_full: bool = True) -> dict:
    beam_ids = json.loads((pdir / "PlannerBeams.json").read_text())["IDs"]
    with h5py.File(pdir / "OptimizationVoxels_Data.h5") as f:
        ct2dose = f["ct_to_dose_voxel_map"][:]
    ovm = json.loads((pdir / "OptimizationVoxels_MetaData.json").read_text())
    ctm = json.loads((pdir / "CT_MetaData.json").read_text())
    n_vox = int(ct2dose.max()) + 1

    # dose-voxel centres = mean position of the CT voxels mapped to them
    o = np.asarray(ctm["origin_xyz_mm"], float)
    s = np.asarray(ctm["resolution_xyz_mm"], float)
    kk, jj, ii = np.nonzero(ct2dose >= 0)
    idx = ct2dose[kk, jj, ii]
    cnt = np.bincount(idx, minlength=n_vox).astype(float)
    centres = np.stack([np.bincount(idx, o[a] + v * s[a], minlength=n_vox) / cnt
                        for a, v in ((0, ii), (1, jj), (2, kk))], 1)

    rows, cols, vals, table, checks = [], [], [], [], []
    off = 0
    for bid in beam_ids:
        meta = json.loads((pdir / "Beams" / f"Beam_{bid}_MetaData.json").read_text())
        with h5py.File(pdir / "Beams" / f"Beam_{bid}_Data.h5") as f:
            spm = f["inf_matrix_sparse"][:]
            bl = {k: f[f"beamlets/{k}"][:].ravel() for k in
                  ("id", "position_x_mm", "position_y_mm", "width_mm", "height_mm", "MLC_leaf_idx")}
            nb = len(bl["id"])
            r, c = spm[:, 0].astype(np.int64), spm[:, 1].astype(np.int64)
            if not np.array_equal(np.sort(bl["id"]), np.arange(nb)) or c.max() >= nb:
                raise ValueError(f"beam {bid}: beamlet ids are not 0..{nb - 1}")
            chk = {"beam": bid, "nnz_sparse": int(len(spm)), "tol": meta["influenceMatrixSparse_tol"]}
            if check_full and "inf_matrix_full" in f:
                full = f["inf_matrix_full"]
                tot_full = 0.0
                nnz_above = 0
                for c0 in range(0, nb, 64):          # stream columns, ~110 MB per block
                    blk = full[:, c0:c0 + 64]
                    tot_full += float(blk.sum(dtype=np.float64))
                    nnz_above += int((blk >= chk["tol"]).sum())
                    if c0 == 0:                      # spot-check values of the first block
                        m = c < 64
                        diff = np.abs(blk[r[m], c[m]] - spm[m, 2]).max()
                        chk["max_abs_diff_first_block"] = float(diff)
                chk["nnz_full_above_tol"] = nnz_above
                chk["dose_kept_by_sparse"] = float(spm[:, 2].sum(dtype=np.float64) / tot_full)
            checks.append(chk)
        rows.append(r)
        cols.append(c + off)
        vals.append(spm[:, 2].astype(np.float32))
        mlc = np.full(nb, -1.0)                       # metadata only; some PortPy files list fewer
        mlc[:min(nb, len(bl["MLC_leaf_idx"]))] = bl["MLC_leaf_idx"][:nb]      # leaf indices than beamlets
        table.append(np.column_stack([np.full(nb, bid), np.full(nb, meta["gantry_angle"]),
                                      bl["id"], bl["position_x_mm"], bl["position_y_mm"],
                                      bl["width_mm"], bl["height_mm"], mlc]))
        off += nb
        print(f"  PortPy beam {bid:>2} (gantry {meta['gantry_angle']:>5}): {nb} beamlets, "
              f"{len(spm) / 1e6:.2f} M nonzeros"
              + (f", sparse keeps {chk['dose_kept_by_sparse'] * 100:.2f} % of the dose"
                 if "dose_kept_by_sparse" in chk else ""), flush=True)

    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n_vox, off), dtype=np.float32)
    A.sum_duplicates()
    table = np.vstack(table)
    meta0 = json.loads((pdir / "Beams" / f"Beam_{beam_ids[0]}_MetaData.json").read_text())
    iso = [meta0["iso_center"][k] for k in ("x_mm", "y_mm", "z_mm")]

    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as f:
        f.attrs.update({"format": "rt_agent_portpy_dij_v1", "patient_id": pdir.name,
                        "source": "PortPy Beams/*_Data.h5 inf_matrix_sparse, stacked by beam",
                        "units": "PortPy influence units (dose per fraction per unit beamlet intensity)",
                        "isocenter_mm": iso, "beam_ids": beam_ids})
        g = f.create_group("dij")
        g.create_dataset("data", data=A.data, compression="gzip")
        g.create_dataset("indices", data=A.indices.astype(np.int32), compression="gzip")
        g.create_dataset("indptr", data=A.indptr.astype(np.int64))
        g.attrs["shape"] = A.shape
        g = f.create_group("beamlets")
        names = ["beam_id", "gantry_deg", "local_id", "x_mm", "y_mm", "width_mm", "height_mm", "mlc_leaf_idx"]
        for k, name in enumerate(names):
            g.create_dataset(name, data=table[:, k])
        g = f.create_group("voxels")
        g.create_dataset("centre_xyz_mm", data=centres.astype(np.float32), compression="gzip")
        g.create_dataset("n_ct_voxels", data=cnt.astype(np.int32), compression="gzip")
        g.create_dataset("ct_to_dose_voxel_map", data=ct2dose, compression="gzip")
        g.attrs["dose_voxel_resolution_xyz_mm"] = ovm["dose_voxel_resolution_xyz_mm"]
        g.attrs["ct_origin_xyz_mm"] = o
        g.attrs["ct_resolution_xyz_mm"] = s
    return {"A": A, "table": table, "beam_ids": beam_ids, "ct2dose": ct2dose, "ct_origin": o,
            "ct_res": s, "centres": centres, "checks": checks, "iso": np.asarray(iso)}


# --------------------------------------------------------------- 2. pyRadPlan matrix
def build_pyradplan_matrix(dicom_dir: Path, out_h5: Path, force: bool, ignore_outside_densities: bool = False) -> Path:
    """5 mm pyRadPlan matrix (pipeline settings). It places the beamlets and is the matrix the
    plan is optimised on; the CT-grid dose uses the same beamlets."""
    from rt_agent.dicom.dose_engine import prepare_patient
    cfg = json.loads((ROOT / "config" / "dicom_lung.json").read_text())["dicom"]["dose_engine"]
    if ignore_outside_densities:
        cfg = {**cfg, "ignore_outside_densities": True}
    return prepare_patient(dicom_dir, out_h5, cfg, force=force)


# ----------------------------------------------------------------------- 3. compare
class _Raster:
    """0.25 mm raster of the beam's-eye-view plane (PortPy's BEV frame)."""
    res = 0.25

    def __init__(self, rects):                 # rects: (x, y, w, h) arrays, union of all
        x, y, w, h = (np.concatenate([r[k] for r in rects]) for k in range(4))
        self.x0, self.y0 = (x - w / 2).min() - 1, (y - h / 2).min() - 1
        self.nx = int(np.ceil(((x + w / 2).max() + 1 - self.x0) / self.res))
        self.ny = int(np.ceil(((y + h / 2).max() + 1 - self.y0) / self.res))

    def mask(self, x, y, w, h):
        m = np.zeros((self.ny, self.nx), bool)
        for a, b, c, d in zip(x, y, w, h):
            i0, i1 = int(round((a - c / 2 - self.x0) / self.res)), int(round((a + c / 2 - self.x0) / self.res))
            j0, j1 = int(round((b - d / 2 - self.y0) / self.res)), int(round((b + d / 2 - self.y0) / self.res))
            m[j0:j1, i0:i1] = True
        return m

    def fraction_inside(self, m, x, y, w, h, n_sub=10):
        """Area fraction of each rectangle that lies inside mask m."""
        f = (np.arange(n_sub) + 0.5) / n_sub - 0.5
        ox, oy = np.meshgrid(f, f)
        px = x[:, None] + ox.ravel()[None] * w[:, None]
        py = y[:, None] + oy.ravel()[None] * h[:, None]
        i = np.floor((px - self.x0) / self.res).astype(int)
        j = np.floor((py - self.y0) / self.res).astype(int)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        inside = np.zeros_like(ok)
        inside[ok] = m[j[ok], i[ok]]
        return inside.mean(1)


def common_field(pp_rect, rp_rect):
    """Unit fluence over the INTERSECTION of both beamlet footprints. Returns the beamlet
    weights for PortPy and pyRadPlan, and the intersection area over each footprint."""
    r = _Raster([pp_rect, rp_rect])
    m_pp, m_rp = r.mask(*pp_rect), r.mask(*rp_rect)
    both = m_pp & m_rp
    return (r.fraction_inside(both, *pp_rect), r.fraction_inside(both, *rp_rect),
            float(both.sum() / m_pp.sum()), float(both.sum() / m_rp.sum()))


def full_matrix_dose(pdir: Path, beam_id: int, w: np.ndarray) -> np.ndarray:
    """Dose of beamlet weights w through PortPy's dense, untruncated inf_matrix_full."""
    with h5py.File(pdir / "Beams" / f"Beam_{beam_id}_Data.h5") as f:
        full = f["inf_matrix_full"]
        d = np.zeros(full.shape[0])
        for c0 in range(0, full.shape[1], 64):
            d += full[:, c0:c0 + 64].astype(np.float64) @ w[c0:c0 + 64]
    return d


def _load_rp_beamlets(rp_h5: Path) -> dict:
    with h5py.File(rp_h5) as h:
        A = sp.csc_matrix((h["dij/data"][:], h["dij/indices"][:], h["dij/indptr"][:]),
                          shape=tuple(h["dij"].attrs["shape"]))
        return {"A": A / float(h["dij"].attrs["normalization"]), "gantry": h["beams/gantry_deg"][:],
                "bix": h["beamlets/beam_index"][:], "bev": h["beamlets/bev_xz_mm"][:].astype(float),
                "w": float(h.attrs["bixel_width_mm"]),
                "info": {"engine": h.attrs["engine"], "settings": json.loads(h.attrs["settings"])}}


def open_field_weights(pp, rp, flip):
    """Per beam: PortPy and pyRadPlan beamlet weights for unit fluence over the common footprint."""
    tab, out = pp["table"], []
    for b_rp, g in enumerate(rp["gantry"]):
        sel_pp = np.flatnonzero(np.abs(tab[:, 1] - g) < 0.5)
        sel_rp = np.flatnonzero(rp["bix"] == b_rp)
        n = len(sel_rp)
        pp_rect = tuple(tab[sel_pp, k] for k in (3, 4, 5, 6))
        rp_rect = (flip[0] * rp["bev"][sel_rp, 0], flip[1] * rp["bev"][sel_rp, 1],
                   np.full(n, rp["w"]), np.full(n, rp["w"]))
        w_pp, w_rp, cov_pp, cov_rp = common_field(pp_rect, rp_rect)
        out.append({"gantry": float(g), "sel_pp": sel_pp, "sel_rp": sel_rp, "w_pp": w_pp, "w_rp": w_rp,
                    "common_over_portpy_footprint": round(cov_pp, 4),
                    "common_over_pyradplan_footprint": round(cov_rp, 4)})
    return out


def pick_flip(pp, rp, to_ct, sel):
    """BEV axis conventions differ between PortPy and pyRadPlan. Pick the flip whose open
    fields agree best, cheaply: sparse PortPy matrix and the stored pyRadPlan matrix, compared at
    the CT voxels PortPy covers (pyRadPlan's 5 mm voxel containing each one). Only the sign
    convention is decided here; the comparison itself is done on the CT grid."""
    best = None
    for flip in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        ref = ev = 0
        for f in open_field_weights(pp, rp, flip):
            ref = ref + to_ct(np.asarray(pp["A"][:, f["sel_pp"]] @ f["w_pp"]).ravel())
            ev = ev + np.asarray(rp["A"][:, f["sel_rp"]] @ f["w_rp"]).ravel()[sel]
        m = ref > 0.2 * ref.max()
        k = float((ev[m] * ref[m]).sum() / (ev[m] ** 2).sum())
        rms = float(np.sqrt(((k * ev[m] - ref[m]) ** 2).mean()) / ref.max())
        print(f"  BEV flip {flip}: relative RMS {rms * 100:.2f} %", flush=True)
        if best is None or rms < best[1]:
            best = (flip, rms)
    return best[0]


def rp_5mm_index_of_ct_voxels(rp_h5: Path, ct_voxels, ct_shape, ct_origin, ct_res):
    """Flat index of the pyRadPlan 5 mm voxel containing each CT voxel centre (flip test only)."""
    with h5py.File(rp_h5) as h:
        o = np.asarray(h["dose_grid"].attrs["origin_xyz_mm"], float)
        s = np.asarray(h["dose_grid"].attrs["spacing_xyz_mm"], float)
        shp = tuple(int(v) for v in h["dose_grid"].attrs["shape_zyx"])
    kz, jy, ix = np.unravel_index(ct_voxels, ct_shape)
    xyz = np.stack([ct_origin[0] + ix * ct_res[0], ct_origin[1] + jy * ct_res[1], ct_origin[2] + kz * ct_res[2]])
    idx = [np.clip(np.rint((xyz[a] - o[a]) / s[a]).astype(int), 0, shp[2 - a] - 1) for a in range(3)]
    return np.ravel_multi_index((idx[2], idx[1], idx[0]), shp)


def compare_ct_grid(pp: dict, rp_h5: Path, out_dir: Path, pdir: Path, dicom_dir: Path,
                    ignore_outside_densities: bool = False, attenuation_m: float | None = None,
                    match_support: bool = False, lattice: bool = False, flip=None) -> dict:
    """Open-field comparison with both doses on the CT voxels (see rt_agent/dicom/ct_grid.py):
    PortPy dose voxels spread onto their CT voxels, pyRadPlan computed on the CT grid itself.
    PortPy side: untruncated inf_matrix_full. attenuation_m / match_support: see ct_grid.py.
    lattice: pyRadPlan's rays on PortPy's beamlet lattice (ct_grid.portpy_lattice_stf), so the open
    field is every PortPy beamlet at weight 1 in BOTH engines (no common-footprint weighting).
    flip: BEV axis signs; None = pick_flip."""
    from rt_agent.dicom.ct_grid import (PyRadPlanCTGrid, crop_box, dicom_ct_geometry, portpy_masks_on_ct,
                                        portpy_on_dicom_grid, same_support, to_volume)
    rp = _load_rp_beamlets(rp_h5)
    geom = dicom_ct_geometry(dicom_dir)                                # the reference frame
    cm = portpy_on_dicom_grid(pdir, geom)                              # PortPy placed by physical position
    sel, W, ct_shape = cm["ct_voxels"], cm["W"], cm["shape_zyx"]
    to_ct = lambda d: W @ d                                            # noqa: E731
    print(f"  comparison voxels: {len(sel)} DICOM CT voxels ({geom['spacing_xyz'][0]} x {geom['spacing_xyz'][1]} x "
          f"{geom['spacing_xyz'][2]} mm) inside PortPy's dose voxels (placed by physical position)", flush=True)
    if flip is None:
        flip = pick_flip(pp, rp, to_ct, rp_5mm_index_of_ct_voxels(rp_h5, sel, ct_shape, geom["origin_xyz"], geom["spacing_xyz"]))
    flip = tuple(int(v) for v in flip)
    rp["A"] = None                                                     # free the 5 mm matrix
    fwd = PyRadPlanCTGrid(dicom_dir, rp["info"]["settings"], sel,
                          ignore_outside_densities=ignore_outside_densities, check_h5=rp_h5,
                          progress=lambda m: print(m, flush=True), attenuation_m=attenuation_m,
                          **({"portpy_beamlets": pp["table"], "flip": flip} if lattice else {}))
    if not (np.allclose(fwd.origin_xyz, geom["origin_xyz"]) and np.allclose(fwd.spacing_xyz, geom["spacing_xyz"])
            and fwd.shape_zyx == tuple(ct_shape)):
        raise RuntimeError("pyRadPlan's CT grid differs from the DICOM headers")
    if tuple(ct_shape) != tuple(pp["ct2dose"].shape):
        raise RuntimeError("DICOM CT and PortPy CT have different sizes: PortPy's masks would not apply")

    if lattice:                                                        # every PortPy beamlet, both engines
        fields = []
        for b_rp, g in enumerate(rp["gantry"]):
            sel_pp = np.flatnonzero(np.abs(pp["table"][:, 1] - g) < 0.5)
            fields.append({"gantry": float(g), "sel_pp": sel_pp, "w_pp": np.ones(len(sel_pp)),
                           "w_rp": np.ones(fwd.n_per_beam[b_rp]),
                           "common_over_portpy_footprint": 1.0, "common_over_pyradplan_footprint": 1.0})
    else:
        fields = open_field_weights(pp, rp, flip)
    D_pp = np.zeros((len(sel), len(fields)), np.float32)
    D_rp = np.zeros((len(sel), len(fields)), np.float32)
    D_pp_native = np.zeros((W.shape[1], len(fields)), np.float32)    # PortPy on its own dose voxels
    for b, f in enumerate(fields):
        d = full_matrix_dose(pdir, int(pp["table"][f["sel_pp"][0], 0]), f["w_pp"])
        D_pp_native[:, b] = d
        D_pp[:, b] = to_ct(d)                                          # PortPy at each CT voxel's position
        D_rp[:, b] = fwd.beam_dose(b, f["w_rp"])
    D_rp_all = D_rp.copy()
    if match_support:                                                  # only where PortPy has dose
        D_rp = same_support(D_rp, D_pp)

    box, inner = crop_box(sel, ct_shape)
    bshape = tuple(s_.stop - s_.start for s_ in box)
    spacing_zyx = pp["ct_res"][::-1]
    ref_t, ev_t = D_pp.sum(1).astype(float), D_rp.sum(1).astype(float)
    m = ref_t > 0.2 * ref_t.max()
    k = float((ev_t[m] * ref_t[m]).sum() / (ev_t[m] ** 2).sum())
    rms = float(np.sqrt(((k * ev_t[m] - ref_t[m]) ** 2).mean()) / ref_t.max())
    vol = lambda v: to_volume(v, inner, bshape, fill=0.0)

    res = {"grid": "CT voxels", "voxel_size_xyz_mm": [float(v) for v in pp["ct_res"]],
           "n_voxels": int(len(sel)), "flip_xy": flip, "portpy_reference": "inf_matrix_full",
           "pyradplan_dose": "pyRadPlan forward dose computed on the CT grid (no resampling)",
           "pyradplan_beamlets": ("PortPy's beamlet lattice (two 2.5 mm rays per 2.5 x 5 mm PortPy beamlet)"
                                  if lattice else "pyRadPlan's own 5 mm grid (common-footprint fluence)"),
           "portpy_dose": "PortPy dose interpolated (trilinear) at each DICOM CT voxel centre from its dose-voxel centres (physical position)",
           "portpy_position_source": cm["coordinates_source"],
           "ignore_outside_densities": bool(ignore_outside_densities),
           "attenuation_m_per_mm": attenuation_m, "match_support": bool(match_support),
           "pyradplan_dose_outside_portpy_support_fraction":
               round(float(1 - D_rp.sum() / D_rp_all.sum()), 4) if match_support else None,
           "global_scale_portpy_per_pyradplan": k, "pyradplan": rp["info"], "per_beam": []}
    for b, f in enumerate(fields):
        r, e = D_pp[:, b].astype(float), D_rp[:, b].astype(float)
        mb = r > 0.2 * r.max()
        kb = float((e[mb] * r[mb]).sum() / (e[mb] ** 2).sum())
        gpr, _ = gamma_pass_rate(vol(r), vol(k * e), spacing_zyx)
        res["per_beam"].append({"gantry": f["gantry"], "scale": round(kb, 5), "scale_rel_to_global": round(kb / k, 4),
                                "common_over_portpy_footprint": f["common_over_portpy_footprint"],
                                "common_over_pyradplan_footprint": f["common_over_pyradplan_footprint"],
                                "gamma_3pct_3mm": round(gpr, 4)})
        print(f"  beam {f['gantry']:.0f}: scale/global {kb / k:.4f}, gamma 3%/3mm {gpr:.4f}", flush=True)
    ref, ev = vol(ref_t), vol(k * ev_t)
    g33, n = gamma_pass_rate(ref, ev, spacing_zyx)
    g22, _ = gamma_pass_rate(ref, ev, spacing_zyx, dd=0.02, dta_mm=2.0)
    with h5py.File(pdir / "CT_Data.h5") as f:
        hu = f["ct_hu_3d"][:].ravel()[sel].astype(float)
    hi = ref_t > 0.5 * ref_t.max()
    evk = k * ev_t
    res["total"] = {
        "relative_rms_above_20pct": round(rms, 4),
        "gamma_3pct_3mm": round(g33, 4), "gamma_2pct_2mm": round(g22, 4), "gamma_points": n,
        "ratio_pyradplan_over_portpy_by_tissue_above_50pct": {
            name: round(float(np.mean(evk[hi & t] / ref_t[hi & t])), 4) if (hi & t).any() else None
            for name, t in [("lung", hu < -500), ("soft_tissue", (hu >= -500) & (hu < 300)), ("bone", hu >= 300)]},
    }
    masks = portpy_masks_on_ct(pdir, sel)
    norm = float(ref_t[masks["PTV"]].mean())
    res["structures_rel_to_portpy_ptv_mean"] = {
        c: {"voxels": int(len(v)), "portpy_mean": round(float(ref_t[v].mean() / norm), 4),
            "pyradplan_mean": round(float(evk[v].mean() / norm), 4),
            "portpy_max": round(float(ref_t[v].max() / norm), 4), "pyradplan_max": round(float(evk[v].max() / norm), 4)}
        for c, v in masks.items() if len(v) and c not in ("BODY", "SKIN")}
    np.savez_compressed(out_dir / "open_fields_on_ct_grid.npz", portpy_per_beam=D_pp, portpy_native_per_beam=D_pp_native, pyradplan_raw_per_beam=D_rp,
                        **({"pyradplan_raw_per_beam_all_voxels": D_rp_all} if match_support else {}),
                        k=k, ct_voxels=sel, ct_shape_zyx=np.asarray(ct_shape), ct_origin_xyz=pp["ct_origin"],
                        ct_spacing_xyz=pp["ct_res"], gantry=np.asarray([f["gantry"] for f in fields]))
    # figure: same layout as before, on the CT voxels' bounding box
    lo = np.array([s_.start for s_ in box])                            # z, y, x
    origin_box = pp["ct_origin"] + lo[::-1] * pp["ct_res"]
    hu_vol = to_volume(hu, inner, bshape, fill=-1000.0)
    g0 = [(f["gantry"], vol(D_pp[:, b]), vol(D_rp[:, b]), None) for b, f in enumerate(fields) if abs(f["gantry"]) < 0.5]
    plot(ref, ev, hu_vol, g0, k, pp["iso"], origin_box, pp["ct_res"], out_dir / "matrix_comparison_ct_grid.png")
    return res


def plot(ref, ev, hu, bd, k, iso, origin, spacing, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ic = np.rint((iso - origin) / spacing).astype(int)          # x, y, z indices
    vmax = ref.max()
    fig, ax = plt.subplots(3, 4, figsize=(17, 12))
    views = [("axial", lambda v: v[ic[2]]), ("coronal", lambda v: v[:, ic[1]][::-1]),
             ("sagittal", lambda v: v[:, :, ic[0]][::-1])]
    for r, (name, cut) in enumerate(views):
        for c, (title, vol, cm, lim) in enumerate([
                ("PortPy (Eclipse)", ref, "inferno", (0, vmax)),
                ("pyRadPlan x scale", ev, "inferno", (0, vmax)),
                ("pyRadPlan - PortPy", ev - ref, "RdBu_r", (-0.2 * vmax, 0.2 * vmax))]):
            a = ax[r, c]
            asp = 1.0 if name == "axial" else spacing[2] / spacing[0]     # voxels are not cubes
            a.imshow(cut(hu), cmap="gray", vmin=-1000, vmax=400, aspect=asp)
            im = a.imshow(np.ma.masked_where(cut(ref) < 0.05 * vmax, cut(vol)), cmap=cm,
                          vmin=lim[0], vmax=lim[1], alpha=0.75, aspect=asp)
            a.set_title(f"{title} - {name}")
            a.axis("off")
            fig.colorbar(im, ax=a, fraction=0.04)
    # depth dose and lateral profile of the gantry-0 beam (AP: depth along -y)
    g0 = [b for b in bd if abs(b[0]) < 0.5]
    if g0:
        _, r0, e0, _ = g0[0]
        y = origin[1] + np.arange(r0.shape[1]) * spacing[1]
        x = origin[0] + np.arange(r0.shape[2]) * spacing[0]
        ax[0, 3].plot(y, r0[ic[2], :, ic[0]], label="PortPy")
        ax[0, 3].plot(y, k * e0[ic[2], :, ic[0]], "--", label="pyRadPlan x scale")
        ax[0, 3].set_title("Gantry 0 beam: profile along y through isocentre")
        ax[0, 3].set_xlabel("y [mm]")
        ax[0, 3].legend()
        ax[1, 3].plot(x, r0[ic[2], ic[1], :], label="PortPy")
        ax[1, 3].plot(x, k * e0[ic[2], ic[1], :], "--", label="pyRadPlan x scale")
        ax[1, 3].set_title("Gantry 0 beam: lateral profile (x) at isocentre")
        ax[1, 3].set_xlabel("x [mm]")
        ax[1, 3].legend()
    m = ref > 0.1 * vmax
    ax[2, 3].hexbin(ref[m] / vmax, ev[m] / vmax, gridsize=60, bins="log", cmap="viridis")
    ax[2, 3].plot([0, 1.1], [0, 1.1], "w--", lw=1)
    ax[2, 3].set_xlabel("PortPy / max")
    ax[2, 3].set_ylabel("pyRadPlan x scale / max")
    ax[2, 3].set_title("Voxel-by-voxel, all 7 beams")
    fig.suptitle("Same field through both matrices (unit fluence over the common beamlet footprint)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", default="Lung_Patient_3")
    ap.add_argument("--portpy-dir", default=None, help="default: data/data/<patient>")
    ap.add_argument("--dicom-dir", default=None, help="default: data/dicom/<patient>")
    ap.add_argument("--matrix-dir", default="data/matrices", help="where the two matrices are written")
    ap.add_argument("--out", default=None, help="default: results/ct_grid/<patient>/open_fields")
    ap.add_argument("--no-full-check", action="store_true", help="skip inf_matrix_full (truncation check and untruncated PortPy reference)")
    ap.add_argument("--force", action="store_true", help="recompute the pyRadPlan matrix")
    ap.add_argument("--keep-couch", action="store_true",
                    help="pyRadPlan uses the densities outside the contours (couch); default: ignored")
    ap.add_argument("--attenuation-m", type=float, default=ATTENUATION_M,
                    help=f"photon attenuation m (/mm) for pyRadPlan's kernels (default {ATTENUATION_M}, fitted to "
                         "PortPy's depth dose; 0 = the generic machine's own 0.005066)")
    ap.add_argument("--portpy-lattice", action="store_true",
                    help="put pyRadPlan's rays on PortPy's beamlet lattice (default out: open_fields_lattice)")
    ap.add_argument("--flip", type=int, nargs=2, default=None,
                    help="BEV axis signs PortPy (x, y) -> pyRadPlan (x, z); default: picked from the 5 mm matrices")
    ap.add_argument("--no-match-support", action="store_true",
                    help="also count pyRadPlan dose where PortPy's beam dose is zero (default: same support)")
    a = ap.parse_args()
    a.attenuation_m = a.attenuation_m or None
    pdir = Path(a.portpy_dir or ROOT / "data" / "data" / a.patient)
    ddir = Path(a.dicom_dir or ROOT / "data" / "dicom" / a.patient)
    mdir = ROOT / a.matrix_dir / a.patient
    out = Path(a.out or ROOT / "results" / "ct_grid" / a.patient / ("open_fields_lattice" if a.portpy_lattice else "open_fields"))
    out.mkdir(parents=True, exist_ok=True)

    t = time.perf_counter()
    print("[1/3] PortPy: stacking the per-beam influence matrices into one", flush=True)
    pp = build_portpy_matrix(pdir, mdir / "A_portpy.h5", check_full=not a.no_full_check)
    print(f"  -> {mdir / 'A_portpy.h5'}: {pp['A'].shape[0]} voxels x {pp['A'].shape[1]} beamlets, "
          f"{pp['A'].nnz / 1e6:.1f} M nonzeros ({time.perf_counter() - t:.0f} s)", flush=True)

    t = time.perf_counter()
    print("[2/3] pyRadPlan: dose influence matrix from DICOM", flush=True)
    rp = build_pyradplan_matrix(ddir, mdir / ("A_pyradplan.h5" if a.keep_couch else "A_pyradplan_couch_ignored.h5"),
                                a.force, ignore_outside_densities=not a.keep_couch)
    print(f"  -> {rp} ({time.perf_counter() - t:.0f} s)", flush=True)

    print("[3/3] comparing the dose of the same field through both matrices", flush=True)
    res = compare_ct_grid(pp, rp, out, pdir, ddir, ignore_outside_densities=not a.keep_couch,
                          attenuation_m=a.attenuation_m, match_support=not a.no_match_support,
                          lattice=a.portpy_lattice, flip=a.flip)
    res = {"patient": a.patient,
           "portpy": {"file": str(mdir / "A_portpy.h5"), "shape": [int(v) for v in pp["A"].shape],
                      "nnz": int(pp["A"].nnz), "beam_ids": pp["beam_ids"],
                      "sparse_vs_full_checks": pp["checks"]},
           "pyradplan_file": str(rp), **res}
    (out / "comparison_ct_grid.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("global_scale_portpy_per_pyradplan", "flip_xy", "total")},
                     indent=1, default=float))
    print(f"results in {out}")


if __name__ == "__main__":
    main()
