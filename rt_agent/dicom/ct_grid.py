"""PortPy and pyRadPlan doses on the SAME voxels: the CT voxels.

The two engines do not share a dose grid:

  CT                0.98 x 0.98 x 3 mm   (both engines read the same CT)
  PortPy dose voxel 2.93 x 2.93 x 3 mm   = a block of 3 x 3 x 1 CT voxels, listed in PortPy's
                                           ct_to_dose_voxel_map (CT voxel -> dose voxel row)
  pyRadPlan default 5 x 5 x 5 mm         its own resampled grid

Comparing them on pyRadPlan's 5 mm grid (as before) samples PortPy's voxels at points that do
not line up with them, so the voxel-by-voxel differences mix engine differences with
resampling. Here both doses are put on the CT grid of the DICOM (the reference frame):

  PortPy     placed by PHYSICAL position (portpy_on_dicom_grid): each DICOM CT voxel centre
             (ImagePositionPatient + index x PixelSpacing) gets PortPy's dose interpolated
             (trilinear) from PortPy's dose-voxel centres (voxel_coordinate_XYZ_mm). Not by
             voxel index: PortPy's CT_MetaData rounds the pixel spacing (0.98 for 0.9765625 mm),
             so its ct_to_dose_voxel_map is ~1 mm (up to 1.7 mm) away from where its dose
             voxels actually are in a 0.98 mm DICOM frame. Both engines' beams are anchored at
             the RTPLAN isocentre in mm, so in physical coordinates the fields line up.
             (portpy_ct_map, the old index mapping, is kept for reference.)
  pyRadPlan  the dose is computed directly on the CT grid (dose grid = CT grid, same origin,
             same spacing, no resampling), for the CT voxels PortPy has dose for. The influence
             matrix at this resolution would have ~10^9 nonzeros, so the dose of given beamlet
             weights is computed one beam at a time with pyRadPlan's forward calculation
             (weights applied during the calculation, no matrix stored).

The beamlets are the same as in the 5 mm matrix (dose_engine.build_geometry), so weights for
that matrix's columns can be used here unchanged. Or, with `portpy_beamlets`, pyRadPlan's
rays are put on PortPy's own beamlet lattice (portpy_lattice_stf): both engines then take the
same beamlet weights and no fluence is regridded. pyRadPlan's own grid is centred on the
isocentre (ray centres at multiples of the bixel width), PortPy's has a beamlet EDGE at the
isocentre, so at 2.5 mm the two are 1.25 mm apart on every beam.

Two corrections for comparing with PortPy (both optional, off by default):

  attenuation_m   pyRadPlan's generic 6 MV machine attenuates with m = 0.005066 /mm; PortPy's
                  TrueBeam data falls off more slowly with depth. Fitted on the open field of
                  Lung_Patient_3 (gantry 0, soft tissue on the axis, beyond 20 mm radiological
                  depth) the depth trend of pyRadPlan/PortPy vanishes at m = 0.0049 /mm.
  match_support   PortPy's beamlet matrix is exactly zero from ~1 cm outside each field edge
                  (no out-of-field scatter); pyRadPlan has 1-3 % there. same_support() keeps
                  pyRadPlan's dose only where PortPy's dose from the same beam is non-zero, so
                  both doses cover the same voxels.

Research use only.
"""
from __future__ import annotations

import contextlib
import json
import time
import warnings
from pathlib import Path

import h5py
import numpy as np


def portpy_ct_map(portpy_dir: str | Path) -> dict:
    """PortPy's CT -> dose-voxel map and the CT voxels it covers (flat C-order (z, y, x))."""
    portpy_dir = Path(portpy_dir)
    with h5py.File(portpy_dir / "OptimizationVoxels_Data.h5") as f:
        m = f["ct_to_dose_voxel_map"][:]
    sel = np.flatnonzero(m.ravel() >= 0)
    return {"map": m, "ct_voxels": sel, "row": m.ravel()[sel].astype(np.int64), "shape_zyx": m.shape}


def dicom_ct_geometry(dicom_dir: str | Path) -> dict:
    """Voxel-centre origin (x, y, z), spacing (x, y, z) and shape (z, y, x) of the DICOM CT, from
    the headers (ImagePositionPatient, PixelSpacing, slice positions). Axial, unrotated CT only."""
    import pydicom
    from .importer import scan_dicom
    files = scan_dicom(dicom_dir).ct_files
    hdr = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    for h in hdr:
        if not np.allclose([float(v) for v in h.ImageOrientationPatient], [1, 0, 0, 0, 1, 0], atol=1e-4):
            raise ValueError("CT is not axial head-first-supine (ImageOrientationPatient != 1 0 0 0 1 0)")
    z = np.sort([float(h.ImagePositionPatient[2]) for h in hdr])
    dz = np.diff(z)
    if len(z) > 1 and np.ptp(dz) > 1e-3:
        raise ValueError("CT slices are not evenly spaced")
    h0 = hdr[0]
    ps = [float(v) for v in h0.PixelSpacing]                 # row spacing (y), column spacing (x)
    return {"origin_xyz": np.array([float(h0.ImagePositionPatient[0]), float(h0.ImagePositionPatient[1]), z[0]]),
            "spacing_xyz": np.array([ps[1], ps[0], float(dz[0]) if len(z) > 1 else 1.0]),
            "shape_zyx": (len(z), int(h0.Rows), int(h0.Columns))}


def portpy_dose_lattice(portpy_dir: str | Path) -> dict:
    """PortPy's dose voxels as a regular lattice in patient mm: origin, step (x, y, z) and a 3D
    array (z, y, x) of dose-voxel rows (-1 where PortPy has no voxel)."""
    X_all, source = portpy_dose_voxel_xyz(portpy_dir)
    # Older exports (no voxel_coordinate_XYZ_mm): a dose voxel that no CT voxel maps to has no
    # position (0/0 = NaN). It can carry no dose on the CT, so it is left out of the lattice.
    ok = np.isfinite(X_all).all(1)
    X = X_all[ok]
    o = X.min(0)
    approx = np.array([np.median(np.diff(np.unique(np.round(X[:, a], 3)))) for a in range(3)])
    span = X.max(0) - o
    step = np.where(span > 0, span / np.maximum(np.rint(span / approx), 1), approx)   # over the full span
    li = np.rint((X - o) / step).astype(np.int64)
    if np.abs(li * step + o - X).max() > 0.01:
        raise ValueError("PortPy dose voxels are not on a regular lattice")
    n = li.max(0) + 1
    lut = np.full((n[2], n[1], n[0]), -1, np.int64)
    lut[li[:, 2], li[:, 1], li[:, 0]] = np.flatnonzero(ok)
    X = X_all
    return {"origin_xyz": o, "step_xyz": step, "lut_zyx": lut, "n_voxels": len(X), "coordinates_source": source}


def portpy_dose_voxel_xyz(portpy_dir: str | Path) -> tuple[np.ndarray, str]:
    """Physical centre (x, y, z mm) of every PortPy dose voxel, and where it came from.

    PortPy's own voxel_coordinate_XYZ_mm when the patient has it. Older PortPy exports (e.g.
    Lung_Patient_3) do not: then the centre of each voxel's CT block in ct_to_dose_voxel_map,
    at CT_MetaData's origin and spacing. That is only as exact as the (rounded) spacing in the
    metadata; with the same spacing as the DICOM it reduces to placing PortPy by voxel index."""
    portpy_dir = Path(portpy_dir)
    with h5py.File(portpy_dir / "OptimizationVoxels_Data.h5") as f:
        if "voxel_coordinate_XYZ_mm" in f:
            return f["voxel_coordinate_XYZ_mm"][:].astype(np.float64), "voxel_coordinate_XYZ_mm"
        m = f["ct_to_dose_voxel_map"][:]
    ct = json.loads((portpy_dir / "CT_MetaData.json").read_text())
    o, s = np.asarray(ct["origin_xyz_mm"], float), np.asarray(ct["resolution_xyz_mm"], float)
    k, j, i = np.nonzero(m >= 0)
    idx = m[k, j, i]
    cnt = np.bincount(idx).astype(float)
    X = np.stack([np.bincount(idx, o[a] + v * s[a]) / cnt for a, v in ((0, i), (1, j), (2, k))], 1)
    return X, "ct_to_dose_voxel_map block centres at CT_MetaData spacing (no voxel_coordinate_XYZ_mm)"


def portpy_on_dicom_grid(portpy_dir: str | Path, dicom_geom: dict) -> dict:
    """Map from PortPy dose voxels to the DICOM CT voxels by physical position.

    Returns ct_voxels (flat C-order (z, y, x) indices into the DICOM CT: the voxels whose centre
    lies inside PortPy's dose voxels, i.e. every interpolation corner that carries weight exists),
    W (sparse, len(ct_voxels) x n PortPy dose voxels, trilinear weights; dose_ct = W @ dose_portpy)
    and shape_zyx."""
    import scipy.sparse as sp
    L = portpy_dose_lattice(portpy_dir)
    lut, lo, st = L["lut_zyx"], L["origin_xyz"], L["step_xyz"]
    o, s, shape = dicom_geom["origin_xyz"], dicom_geom["spacing_xyz"], dicom_geom["shape_zyx"]
    # DICOM voxel index range covering the lattice's box
    rng = []
    for a in range(3):
        n = shape[2 - a]
        i0 = int(np.clip(np.floor((lo[a] - o[a]) / s[a]), 0, n - 1))
        i1 = int(np.clip(np.ceil((lo[a] + (lut.shape[2 - a] - 1) * st[a] - o[a]) / s[a]), 0, n - 1))
        rng.append(np.arange(i0, i1 + 1))
    # per axis: lattice floor index and fraction for each DICOM index (separable)
    ax = []
    for a in range(3):
        u = (o[a] + rng[a] * s[a] - lo[a]) / st[a]
        u = np.where(np.abs(u - np.rint(u)) < 1e-6, np.rint(u), u)   # exact hits: no neighbour needed
        f0 = np.floor(u).astype(np.int64)
        ax.append((f0, u - f0))
    kz, jy, ix = np.meshgrid(np.arange(len(rng[2])), np.arange(len(rng[1])), np.arange(len(rng[0])), indexing="ij")
    kz, jy, ix = kz.ravel(), jy.ravel(), ix.ravel()
    nzl, nyl, nxl = lut.shape
    w_tot = np.zeros(len(kz))
    ok = np.ones(len(kz), bool)
    cols, wts = [], []
    for cz in (0, 1):
        for cy in (0, 1):
            for cx in (0, 1):
                lz, ly, lx = ax[2][0][kz] + cz, ax[1][0][jy] + cy, ax[0][0][ix] + cx
                w = ((ax[2][1][kz] if cz else 1 - ax[2][1][kz]) * (ax[1][1][jy] if cy else 1 - ax[1][1][jy])
                     * (ax[0][1][ix] if cx else 1 - ax[0][1][ix]))
                inside = (lz >= 0) & (lz < nzl) & (ly >= 0) & (ly < nyl) & (lx >= 0) & (lx < nxl)
                r = np.full(len(kz), -1, np.int64)
                r[inside] = lut[lz[inside], ly[inside], lx[inside]]
                need = w > 1e-9
                ok &= ~need | (r >= 0)
                cols.append(r)
                wts.append(w)
                w_tot += np.where(r >= 0, w, 0)
    keep = np.flatnonzero(ok)
    flat = np.ravel_multi_index((rng[2][kz[keep]], rng[1][jy[keep]], rng[0][ix[keep]]), shape)
    order = np.argsort(flat)
    keep, flat = keep[order], flat[order]
    R, Cc, V = [], [], []
    for r, w in zip(cols, wts):
        m = (w[keep] > 1e-9) & (r[keep] >= 0)
        R.append(np.flatnonzero(m))
        Cc.append(r[keep][m])
        V.append(w[keep][m])
    W = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(Cc))),
                      shape=(len(keep), L["n_voxels"]))
    return {"ct_voxels": flat, "W": W, "shape_zyx": tuple(shape),
            "lattice_step_xyz": st, "lattice_origin_xyz": lo, "coordinates_source": L["coordinates_source"]}


def portpy_on_ct(d_portpy: np.ndarray, row: np.ndarray) -> np.ndarray:
    """PortPy dose per dose voxel (or a (n_dose_voxels, k) array) -> dose per CT voxel."""
    return np.asarray(d_portpy)[row]


def portpy_masks_on_ct(portpy_dir: str | Path, ct_voxels: np.ndarray, names=None) -> dict:
    """PortPy's structure masks (CT grid) as positions into `ct_voxels` (the selected CT voxels).
    These are the original masks; the DICOM export rasterises slightly differently at the edges."""
    pos = np.full(int(np.prod(_ct_shape(portpy_dir))), -1, np.int64)
    pos[ct_voxels] = np.arange(len(ct_voxels))
    out = {}
    with h5py.File(Path(portpy_dir) / "StructureSet_Data.h5") as f:
        for n in names or list(f.keys()):
            if n in f:
                p = pos[np.flatnonzero(f[n][:].ravel())]
                out[n] = p[p >= 0]
    if "LUNG_L" in out and "LUNG_R" in out and "GTV" in out:
        out["LUNGS_NOT_GTV"] = np.setdiff1d(np.union1d(out["LUNG_L"], out["LUNG_R"]), out["GTV"])
    return out


def _ct_shape(portpy_dir):
    with h5py.File(Path(portpy_dir) / "OptimizationVoxels_Data.h5") as f:
        return f["ct_to_dose_voxel_map"].shape


def portpy_lattice_stf(stf, beamlets: np.ndarray, flip=(1, 1), shift_mm=(0.0, 0.0)):
    """A copy of `stf` whose rays sit on PortPy's beamlet lattice instead of pyRadPlan's own.

    beamlets: PortPy table rows (beam_id, gantry_deg, local_id, x_mm, y_mm, width_mm, height_mm),
    BEV isocentre plane. pyRadPlan's photon kernel is a square of the beam's bixel_width, so each
    w x h PortPy beamlet becomes round(h / w) square rays of side w stacked along y; their
    columns summed are that beamlet's column. PortPy (x, y) -> pyRadPlan BEV (flip[0] * x, 0,
    flip[1] * y) (the axis signs found by compare_dose_matrices.pick_flip), plus shift_mm (for
    alignment tests only).

    Returns (stf, ray_owner): ray_owner[b][r] is the beam-local PortPy beamlet index (local_id)
    of ray r of beam b.
    """
    from pyRadPlan.geometry import lps
    from pyRadPlan.stf import Ray
    tab = np.asarray(beamlets, float)
    beams, owners = [], []
    for beam in stf.beams:
        sel = np.flatnonzero(np.abs(tab[:, 1] - float(beam.gantry_angle)) < 0.5)
        if not len(sel):
            raise ValueError(f"no PortPy beamlets for gantry {beam.gantry_angle}")
        w = np.unique(tab[sel, 5])
        h = np.unique(tab[sel, 6])
        if len(w) != 1 or len(h) != 1:
            raise ValueError("PortPy beamlets of one beam have different sizes")
        w, h = float(w[0]), float(h[0])
        n_sub = int(round(h / w))
        if abs(n_sub * w - h) > 1e-6:
            raise ValueError(f"beamlet height {h} mm is not a multiple of its width {w} mm")
        offs = (np.arange(n_sub) + 0.5) * w - h / 2                   # sub-ray centres along y
        rot = np.asarray(lps.get_beam_rotation_matrix(beam.gantry_angle, beam.couch_angle), float)
        src, src_bev = np.asarray(beam.source_point, float), np.asarray(beam.source_point_bev, float)
        template = beam.rays[0].beamlets[0]
        rays, owner = [], []
        for i in sel[np.argsort(tab[sel, 2])]:
            for o in offs:
                pb = np.array([flip[0] * tab[i, 3] + shift_mm[0], 0.0, flip[1] * (tab[i, 4] + o) + shift_mm[1]])
                pw = rot @ pb
                rays.append(Ray(beamlets=[template.model_copy(deep=True)], ray_pos_bev=pb, ray_pos=pw,
                                target_point=2 * pw - src, target_point_bev=2 * pb - src_bev))
                owner.append(int(tab[i, 2]))
        beams.append(beam.model_copy(update={"rays": rays, "bixel_width": w}))
        owners.append(np.asarray(owner, np.int64))
    return stf.model_copy(update={"beams": beams}), owners


class PyRadPlanCTGrid:
    """pyRadPlan forward dose on the CT grid, restricted to `ct_voxels` (flat CT indices).

    beam_dose(b, w) -> dose per CT voxel in `ct_voxels`, raw pyRadPlan units (Gy per fraction
    per unit weight, before the normalisation the H5 matrix stores), for beam b with weights w
    for that beam's beamlets (same order as the H5 matrix columns of beam b).

    With portpy_beamlets (PortPy table, see portpy_lattice_stf) the rays are PortPy's beamlets
    and w is in PortPy's beam-local beamlet order (local_id); check_h5 does not apply.
    """

    def __init__(self, dicom_dir, engine_opts: dict, ct_voxels: np.ndarray,
                 ignore_outside_densities: bool | None = None, check_h5: str | Path | None = None,
                 progress=print, attenuation_m: float | None = None,
                 portpy_beamlets: np.ndarray | None = None, flip=(1, 1), shift_mm=(0.0, 0.0)):
        from .dose_engine import _settings, build_geometry
        from .importer import scan_dicom
        from pyRadPlan.core import Grid

        s = _settings({k: v for k, v in engine_opts.items() if k != "ignore_outside_densities_note"})
        if ignore_outside_densities is None:                       # default: as the matrix was made
            ignore_outside_densities = bool(s.get("ignore_outside_densities"))
        g = build_geometry(scan_dicom(dicom_dir), s, progress=lambda *a: None)
        self.ct, self.cst_plan, self.stf, self.pln = g["ct"], g["cst_plan"], g["stf"], g["pln"]
        self.ct_voxels = np.asarray(ct_voxels, np.int64)
        self.origin_xyz = np.asarray(self.ct.origin, float)          # of the FULL CT (checked by callers)
        self.spacing_xyz = np.asarray([self.ct.resolution[k] for k in "xyz"], float)
        self.shape_zyx = tuple(int(v) for v in self.ct.cube_hu.GetSize()[::-1])
        self._calc_vox = self.ct_voxels
        import os
        if os.environ.get("RT_CTGRID_CROP", "0") == "1":
            # Memory (large patients, e.g. Lung_Patient_3): pyRadPlan ray-traces the whole CT cube.
            # With ignore_outside_densities the density outside the selected voxels is zero anyway,
            # so the CT is cropped to the selected voxels' bounding box plus a margin: same
            # densities on every ray, same voxel positions (the cropped image keeps its physical
            # origin), hence the same dose; only empty (zero-density) CT is dropped.
            if not ignore_outside_densities:
                raise ValueError("RT_CTGRID_CROP needs ignore_outside_densities (else densities outside would be lost)")
            import SimpleITK as sitk
            from pyRadPlan.ct import create_ct
            from pyRadPlan.cst import StructureSet
            kz, jy, ix = np.unravel_index(self.ct_voxels, self.shape_zyx)
            lo = np.array([max(ix.min() - 6, 0), max(jy.min() - 6, 0), max(kz.min() - 2, 0)])
            hi = np.array([min(ix.max() + 7, self.shape_zyx[2]), min(jy.max() + 7, self.shape_zyx[1]),
                           min(kz.max() + 3, self.shape_zyx[0])])
            roi = lambda im: sitk.RegionOfInterest(im, [int(v) for v in hi - lo], [int(v) for v in lo])  # noqa: E731
            derived = {"mask", "grid", "indices", "indices_numpy", "_numpy_mask", "center_of_mass",
                       "principal_axes", "shape_parameters"}
            self.ct = create_ct(cube_hu=roi(self.ct.cube_hu))
            self.cst_plan = StructureSet(vois=[type(v)(**{**v.model_dump(exclude=derived), "mask": roi(v.mask)})
                                               for v in self.cst_plan.vois], ct_image=self.ct)
            csz = self.ct.cube_hu.GetSize()                          # (x, y, z)
            self._calc_vox = np.ravel_multi_index((kz - lo[2], jy - lo[1], ix - lo[0]), (csz[2], csz[1], csz[0]))
            progress(f"  CT cropped for the dose calculation: {tuple(int(v) for v in csz[::-1])} of {self.shape_zyx} (z, y, x)")
        grid = Grid.from_sitk_image(self.ct.cube_hu)              # dose grid = CT grid, exactly
        self.pln.prop_dose_calc = {"dose_grid": grid, "voxel_sub_ix": self._calc_vox,
                                   "geometric_lateral_cutoff": float(s["lateral_cutoff_mm"]),
                                   **({"ignore_outside_densities": True} if ignore_outside_densities else {})}
        self.ray_owner = None
        if portpy_beamlets is not None:
            self.stf, self.ray_owner = portpy_lattice_stf(self.stf, portpy_beamlets, flip, shift_mm)
            check_h5 = None
            self.n_per_beam = [int(o.max()) + 1 for o in self.ray_owner]
        else:
            self.n_per_beam = [sum(len(r.beamlets) for r in b.rays) for b in self.stf.beams]
        self.gantry = [float(b.gantry_angle) for b in self.stf.beams]
        if check_h5 is not None:                                   # same beamlets as the 5 mm matrix?
            with h5py.File(check_h5) as h:
                bev = h["beamlets/bev_xz_mm"][:]
            mine = np.array([(r.ray_pos_bev[0], r.ray_pos_bev[2]) for b in self.stf.beams for r in b.rays])
            if mine.shape != bev.shape or np.abs(mine - bev).max() > 1e-3:
                raise RuntimeError(f"beamlets differ from {check_h5}: the weights would not match")
        self.progress = progress
        self.attenuation_m = None if attenuation_m is None else float(attenuation_m)

    @contextlib.contextmanager
    def _machine(self):
        """Use attenuation_m for the photon kernels while the dose is calculated."""
        if self.attenuation_m is None:
            yield
            return
        import pyRadPlan.dose.engines._base as base
        orig = base.load_from_name

        def load(mode, name):
            mach = orig(mode, name)
            for kern in getattr(mach, "pb_kernels", {}).values():
                kern.m = self.attenuation_m
            return mach
        base.load_from_name = load
        try:
            yield
        finally:
            base.load_from_name = orig

    def beam_dose(self, b: int, w: np.ndarray) -> np.ndarray:
        import SimpleITK as sitk
        from pyRadPlan import calc_dose_forward
        w = np.asarray(w, np.float32)
        if len(w) != self.n_per_beam[b]:
            raise ValueError(f"beam {b}: {len(w)} weights for {self.n_per_beam[b]} beamlets")
        stf = self.stf.model_copy(deep=True)
        stf.beams = [stf.beams[b]]
        if self.ray_owner is not None:                             # PortPy weight -> each of its rays
            w = w[self.ray_owner[b]]
            keep = np.flatnonzero(w > 0)                           # zero-weight rays add nothing
            stf.beams[0].rays = [stf.beams[0].rays[i] for i in keep]
            w = w[keep]
            if not len(w):
                return np.zeros(len(self.ct_voxels), np.float32)
        t = time.perf_counter()
        vox = self._calc_vox                                       # CT voxels (of the cropped CT if RT_CTGRID_CROP)
        with warnings.catch_warnings(), self._machine(), _batched_raytrace():
            warnings.simplefilter("ignore")
            res = calc_dose_forward(self.ct, self.cst_plan, stf, self.pln, w)
        d = sitk.GetArrayViewFromImage(res["physical_dose"]).ravel()[vox]
        d = d.astype(np.float32)
        self.progress(f"  pyRadPlan on CT grid, beam {self.gantry[b]:.0f}: {time.perf_counter() - t:.0f} s")
        return d


@contextlib.contextmanager
def _batched_raytrace():
    """Memory: pyRadPlan's Siddon ray tracer traces the whole ray matrix of a beam in one
    vectorised call (rays x plane crossings, several GB for a large field). With RT_RAYTRACE_BATCH
    (rays per call) the rays are traced in batches and concatenated. Every ray is traced on its
    own and the crossing count per ray is the same for all rays (one column per CT plane), so the
    result is identical; only the peak memory drops."""
    import os
    batch = int(os.environ.get("RT_RAYTRACE_BATCH", "0") or 0)
    if batch <= 0:
        yield
        return
    from pyRadPlan.raytracer._siddon import RayTracerSiddon
    orig = RayTracerSiddon._trace_rays_device

    def traced(self, isocenter, source_points, target_points):
        n = target_points.shape[0]
        if n <= batch:
            return orig(self, isocenter, source_points, target_points)
        L, R, X = [], [], []
        for a in range(0, n, batch):
            sp_ = source_points if source_points.shape[0] == 1 else source_points[a:a + batch]
            ln, rh, ix = orig(self, isocenter, sp_, target_points[a:a + batch])
            L.append(ln), R.append(rh), X.append(ix)
        width = max(x.shape[1] for x in X)

        def pad(arr, fill):
            if arr.shape[1] == width:
                return arr
            out = np.full((arr.shape[0], width), fill, dtype=arr.dtype)
            out[:, :arr.shape[1]] = arr
            return out
        lengths = np.concatenate([pad(np.asarray(x), np.nan) for x in L])
        ix = np.concatenate([pad(np.asarray(x), -1) for x in X])
        rho = [np.concatenate([pad(np.asarray(r[c]), np.nan) for r in R]) for c in range(len(R[0]))]
        return lengths, rho, ix
    RayTracerSiddon._trace_rays_device = traced
    try:
        yield
    finally:
        RayTracerSiddon._trace_rays_device = orig


def same_support(d_pyradplan: np.ndarray, d_portpy: np.ndarray) -> np.ndarray:
    """pyRadPlan dose set to 0 where PortPy's dose from the same beam is 0 (per column)."""
    return np.where(np.asarray(d_portpy) > 0, d_pyradplan, 0).astype(np.asarray(d_pyradplan).dtype)


def crop_box(ct_voxels: np.ndarray, shape_zyx) -> tuple[tuple[slice, ...], np.ndarray]:
    """Bounding box of the selected CT voxels, and their flat positions inside that box."""
    zyx = np.array(np.unravel_index(ct_voxels, shape_zyx))
    lo, hi = zyx.min(1), zyx.max(1) + 1
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    inner = np.ravel_multi_index(tuple(zyx - lo[:, None]), tuple(hi - lo))
    return box, inner


def to_volume(values: np.ndarray, inner: np.ndarray, box_shape, fill=np.nan) -> np.ndarray:
    """Values on the selected CT voxels -> 3D array over their bounding box (fill elsewhere)."""
    out = np.full(int(np.prod(box_shape)), fill, dtype=np.float64)
    out[inner] = values
    return out.reshape(box_shape)


__all__ = ["dicom_ct_geometry", "portpy_dose_voxel_xyz", "portpy_dose_lattice", "portpy_on_dicom_grid", "portpy_ct_map", "portpy_on_ct", "portpy_masks_on_ct", "PyRadPlanCTGrid", "same_support", "crop_box", "to_volume"]
