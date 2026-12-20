"""DICOM backend: plan on your own CT / RTSTRUCT / RTPLAN with a self-computed dose matrix.

    DICOM folder --(rt_agent.dicom, pyRadPlan pencil beam)--> H5 with dij
                 --(this file, CVXPY)--> optimal beamlet intensities --> dose = A x

The optimization mirrors PortPy's (portpy/photon/optimization.py) so that the
agent sees the same objectives, ids, weights and constraint types as with the
PortPy backend:

  quadratic-overdose   w/|S| * sum(max(d_S - D, 0)^2)
  quadratic-underdose  w/|S| * sum(max(D - d_S, 0)^2)
  quadratic            w/|S| * sum(d_S^2)
  linear-overdose      w/|S| * sum(max(d_S - D, 0))
  smoothness-quadratic w * (0.6/ncols * |Qx x|^2 + 0.4/nrows * |Qy x|^2)
  max_dose / mean_dose hard constraints

with doses per fraction (d = A x). Reported metrics are total doses (x n_fractions).
Differences to PortPy: the dose matrix comes from an open-source pencil-beam
engine instead of Eclipse, and voxels outside every beam's reach are not given
to the optimizer (they get no dose either way) but do count in every metric.
"""
from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import scipy.sparse as sp

from .base import (Objective, PlanningBackend, SolveResult, cumulative_dvh,
                   dose_at_volume, volume_at_dose)

ROOT = Path(__file__).resolve().parents[2]


def _objective_id(i: int, obj: dict) -> str:  # same ids as the PortPy backend
    struct = obj.get("structure_name", "")
    return f"obj{i}_{obj['type']}" + (f"_{struct}" if struct else "")


# ----------------------------------------------------------- structure algebra
class _StructureAlgebra:
    """Evaluates PortPy structure definitions on the dose grid, e.g.
    "(LUNG_L | LUNG_R) - GTV", "(PTV+5) - PTV", "(PTV + inf) - (PTV + 50)".
    `A + n` grows A by n mm (n = inf: the whole body); | union, & intersection,
    - difference. Everything is clipped to the body."""

    TOKEN = re.compile(r"\s*(?:(\d+(?:\.\d+)?|inf)|([A-Za-z_][A-Za-z0-9_]*)|(.))")

    def __init__(self, masks: dict[str, np.ndarray], body: np.ndarray, spacing_zyx):
        self.masks, self.body, self.spacing = masks, body, spacing_zyx
        self._dist: dict[str, np.ndarray] = {}

    def evaluate(self, expr: str) -> np.ndarray:
        self.toks = [(n, s, o) for n, s, o in self.TOKEN.findall(expr) if (n or s or o.strip())]
        self.pos = 0
        out = self._expr()
        if self.pos != len(self.toks):
            raise ValueError(f"cannot parse structure definition '{expr}'")
        return out & self.body

    def _peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else ("", "", "")

    def _expr(self):
        left = self._term()
        while self._peek()[2] in ("|", "&", "-"):
            op = self.toks[self.pos][2]; self.pos += 1
            right = self._term()
            left = left | right if op == "|" else left & right if op == "&" else left & ~right
        return left

    def _term(self):
        n, s, o = self._peek()
        if o == "(":
            self.pos += 1
            val = self._expr()
            if self._peek()[2] != ")":
                raise ValueError("missing ')'")
            self.pos += 1
        elif s:
            self.pos += 1
            if s not in self.masks:
                raise KeyError(s)
            val, name = self.masks[s], s
            if self._peek()[2] == "+" and self.pos + 1 < len(self.toks) and self.toks[self.pos + 1][0]:
                margin = self.toks[self.pos + 1][0]
                self.pos += 2
                val = self._grow(name, float("inf") if margin == "inf" else float(margin))
            return val
        else:
            raise ValueError(f"unexpected token {o or n}")
        return val

    def _grow(self, name: str, mm: float) -> np.ndarray:
        if np.isinf(mm):
            return self.body.copy()
        if name not in self._dist:
            from scipy.ndimage import distance_transform_edt
            self._dist[name] = distance_transform_edt(~self.masks[name], sampling=self.spacing)
        return self._dist[name] <= mm + 1e-6


# --------------------------------------------------------------------- backend
class DicomBackend(PlanningBackend):
    name = "dicom"

    def __init__(self, patient_id: str, dicom_dir: str | None = None, dicom_root: str = "data/dicom",
                 cache_dir: str = "data/dicom_cache", protocol: str = "config/protocols/lung_2Gy_30Fx.json",
                 dose_engine: dict | None = None, solver: str = "SCS", solver_kwargs: dict | None = None,
                 tunable_types: list[str] | None = None, weight_bounds_factor: float = 100.0,
                 sparsify_rel_tol: float = 0.01, correction_iterations: int = 1,
                 constraint_repair_passes: int = 2, constraint_buffer_frac: float = 0.01,
                 force_recompute: bool = False, verbose: bool = False, progress=None,
                 optimization_grid_mm: list[float] | None = None):
        """optimization_grid_mm: optional coarser grid for the optimizer only, e.g. [5, 5, 6]
        for a CT-resolution (Monte Carlo) matrix. Dose-grid voxels are grouped into blocks of
        round(mm / spacing) voxels per axis; the optimizer sees each block's mean dose, and a
        structure contains a block if at least half of the block's voxels are in it. Every
        hard-constraint check, scorecard metric and DVH is read on the same blocks (a CT-voxel
        Monte Carlo dose has several percent noise per voxel, so single-voxel maxima are noise);
        the dose figures use the full-resolution dose. None (default): optimize on the dose grid itself."""
        from ..dicom import prepare_patient
        from ..dicom.dose_engine import cache_name

        self.patient_id = patient_id
        self.sparsify_rel_tol = float(sparsify_rel_tol)
        self.correction_iterations = int(correction_iterations)
        self.constraint_repair_passes = int(constraint_repair_passes)
        self.constraint_buffer_frac = float(constraint_buffer_frac)
        self.solver, self.solver_kwargs, self.verbose = solver, solver_kwargs or {}, verbose
        self.optimization_grid_mm = optimization_grid_mm
        _abs = lambda p: Path(p) if Path(p).is_absolute() else ROOT / p
        src = _abs(dicom_dir) if dicom_dir else _abs(dicom_root) / patient_id
        self.h5_path = prepare_patient(src, _abs(cache_dir) / cache_name(patient_id, dose_engine), dose_engine,
                                       force=force_recompute,
                                       progress=progress or (lambda m: None))
        self._load_h5()
        self.protocol = json.loads(_abs(protocol).read_text())
        self._build_structures()
        self._build_optimization_grid()
        self._build_problem_data(tunable_types or ["quadratic-overdose", "quadratic-underdose", "quadratic",
                                                   "linear-overdose", "linear-underdose"],
                                 weight_bounds_factor)

    # ------------------------------------------------------------------ loading
    def _load_h5(self) -> None:
        with h5py.File(self.h5_path, "r") as f:
            a = dict(f.attrs)
            self.rx_gy = float(a["prescription_gy"])
            self.n_fx = int(a["n_fractions"])
            self.structure_map: dict[str, str] = json.loads(a["structure_map"])  # canonical -> ROI
            self.notes = json.loads(a["notes"])
            self.engine = a["engine"]
            g = f["dij"]
            self.A = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]),
                                   shape=tuple(g.attrs["shape"]))
            # kept column-compressed: a CT-grid Monte Carlo matrix (1e8+ entries) has no room for
            # a row-compressed copy; full doses are matrix-vector products, which CSC does fine
            dg = f["dose_grid"]
            self.shape_zyx = tuple(int(v) for v in dg.attrs["shape_zyx"])
            self.spacing_xyz = np.asarray(dg.attrs["spacing_xyz_mm"], float)
            self.origin_xyz = np.asarray(dg.attrs["origin_xyz_mm"], float)
            self.roi_voxels = {k: f["structures"][k]["voxels"][:] for k in f["structures"]}
            self.roi_types = {k: f["structures"][k].attrs["voi_type"] for k in f["structures"]}
            self.beam_index = f["beamlets"]["beam_index"][:]
            self.bev_xz = f["beamlets"]["bev_xz_mm"][:]
            self.bixel_width = float(a["bixel_width_mm"])
            self.gantry = f["beams"]["gantry_deg"][:]
            self.reference_dose = (f["reference_dose"]["dose_gy"][:].ravel()
                                   if "reference_dose" in f else None)

    def _mask(self, idx: np.ndarray) -> np.ndarray:
        m = np.zeros(int(np.prod(self.shape_zyx)), bool)
        m[idx] = True
        return m.reshape(self.shape_zyx)

    def _build_structures(self) -> None:
        """Canonical + derived structures as boolean masks on the dose grid."""
        masks = {canon: self._mask(self.roi_voxels[roi]) for canon, roi in self.structure_map.items()}
        for roi, idx in self.roi_voxels.items():   # original ROI names stay usable too
            masks.setdefault(roi, self._mask(idx))
        if "BODY" in masks:
            body = masks["BODY"]
        else:
            ext = [r for r, t in self.roi_types.items() if t == "EXTERNAL"]
            body = self._mask(self.roi_voxels[ext[0]]) if ext else np.ones(self.shape_zyx, bool)
            if not ext:
                self.notes.append("No BODY/EXTERNAL contour: the whole dose grid counts as body.")
        masks["BODY"] = body
        alg = _StructureAlgebra(masks, body, self.spacing_xyz[::-1])

        defs = {}
        for item in self.protocol["objective_functions"] + self.protocol.get("constraints", []):
            if item.get("structure_def"):
                defs[item["structure_name"]] = item["structure_def"]
        if "LUNGS_NOT_GTV" not in masks and "LUNGS_NOT_GTV" not in defs:
            defs["LUNGS_NOT_GTV"] = "(LUNG_L | LUNG_R) - GTV"
        for name, d in defs.items():
            if name in masks:
                continue
            try:
                masks[name] = alg.evaluate(d)
            except KeyError as e:
                # e.g. no GTV: fall back to the structure without the missing part
                if name == "LUNGS_NOT_GTV" and "LUNG_L" in masks and "LUNG_R" in masks:
                    masks[name] = (masks["LUNG_L"] | masks["LUNG_R"]) & body
                    self.notes.append("No GTV contour: LUNGS_NOT_GTV = LUNG_L | LUNG_R.")
                elif name == "LUNGS_NOT_GTV" and "LUNGS" in masks:
                    masks[name] = masks["LUNGS"] & ~masks.get("GTV", np.zeros_like(body))
                else:
                    self.notes.append(f"Structure {name} = '{d}' skipped: missing {e}.")
        self.masks = masks
        self.vox = {k: np.flatnonzero(m.ravel()) for k, m in masks.items()}

    def _build_optimization_grid(self) -> None:
        """Matrix and structure voxels the optimizer works on (see optimization_grid_mm).
        Without a coarser grid they are the dose-grid ones themselves."""
        self.block = (1, 1, 1)
        if self.optimization_grid_mm:
            self.block = tuple(max(1, int(round(float(mm) / sp_)))
                               for mm, sp_ in zip(self.optimization_grid_mm, self.spacing_xyz))   # x, y, z
        if self.block == (1, 1, 1):
            self.A_og, self.vox_og = self.A, self.vox
            return
        bx, by, bz = self.block
        nz, ny, nx = self.shape_zyx
        cz, cy, cx = -(-nz // bz), -(-ny // by), -(-nx // bx)
        iz, iy, ix = np.meshgrid(np.arange(nz) // bz, np.arange(ny) // by, np.arange(nx) // bx, indexing="ij")
        cidx = ((iz * cy + iy) * cx + ix).ravel().astype(np.int32)       # fine row -> block
        n_c = cz * cy * cx
        count = np.bincount(cidx, minlength=n_c).astype(np.float32)   # fine voxels per block
        self._cidx, self._count = cidx, count
        C = self.A.tocsc()
        blocks = []
        for j0 in range(0, C.shape[1], 256):          # column chunks: bounded temporary memory
            j1 = min(j0 + 256, C.shape[1])
            a, b = C.indptr[j0], C.indptr[j1]
            rows = cidx[C.indices[a:b]]
            vals = C.data[a:b] / count[rows]
            cols = np.repeat(np.arange(j1 - j0, dtype=np.int32), np.diff(C.indptr[j0:j1 + 1]))
            blocks.append(sp.csc_matrix((vals.astype(np.float32), (rows, cols)), shape=(n_c, j1 - j0)))
        self.A_og = sp.hstack(blocks, format="csr", dtype=np.float32)
        del blocks, rows, vals, cols
        self.vox_og = {}
        for k, idx in self.vox.items():
            frac = np.bincount(cidx[idx], minlength=n_c) / count
            sel = np.flatnonzero(frac >= 0.5)
            self.vox_og[k] = sel if len(sel) else np.flatnonzero(frac > 0)   # thin structures: any overlap
        self.notes.append(f"Optimizer on {bx}x{by}x{bz}-voxel blocks "
                          f"({bx * self.spacing_xyz[0]:.3g}x{by * self.spacing_xyz[1]:.3g}x"
                          f"{bz * self.spacing_xyz[2]:.3g} mm, {n_c} blocks); constraints, scorecard and DVH on the blocks, figures on the full grid.")

    def _dose_value(self, v) -> float:
        if isinstance(v, (int, float)):
            return float(v)
        expr = str(v).replace("prescription_gy", repr(self.rx_gy))
        if not re.fullmatch(r"[\d.\s*+/()-]+", expr):
            raise ValueError(f"bad dose expression {v}")
        return float(eval(expr, {"__builtins__": {}}))  # arithmetic only, checked above

    def _build_problem_data(self, tunable_types, bounds_factor) -> None:
        self._objectives: list[Objective] = []
        self._obj_defs = []
        for i, o in enumerate(self.protocol["objective_functions"]):
            s = o.get("structure_name", "")
            if s and (s not in self.vox or len(self.vox[s]) == 0):
                self.notes.append(f"Objective {_objective_id(i, o)} skipped: no structure '{s}'.")
                continue
            w = float(o["weight"])
            self._objectives.append(Objective(
                id=_objective_id(i, o), type=o["type"], structure=s, weight=w,
                tunable=o["type"] in tunable_types, min_weight=w / bounds_factor, max_weight=w * bounds_factor,
                extra={"index": i, **({"dose_gy": self._dose_value(o["dose_gy"])} if "dose_gy" in o else {})}))
            self._obj_defs.append(o)

        # rows the optimizer needs: voxels of used structures that receive dose
        used = {o.structure for o in self._objectives if o.structure}
        self._constraints = []
        for c in self.protocol.get("constraints", []):
            s = c["structure_name"]
            if s not in self.vox or len(self.vox[s]) == 0:
                self.notes.append(f"Constraint {c['type']} {s} skipped: no such structure.")
                continue
            self._constraints.append((c["type"], s, self._dose_value(c["limit_dose_gy"])))
            used.add(s)
        cand = np.unique(np.concatenate([self.vox_og[s] for s in used]))
        A_og = self.A_og.tocsr()
        A_c = A_og[cand]
        if self.sparsify_rel_tol > 0:
            # Like PortPy's sparse influence matrix: drop entries below tol x the beamlet's
            # maximum. Only the optimizer uses the truncated matrix; metrics use the full one.
            colmax = np.asarray(abs(A_og).max(axis=0).todense()).ravel()
            C = A_c.tocoo()
            keep = C.data >= self.sparsify_rel_tol * colmax[C.col]
            A_c = sp.csr_matrix((C.data[keep], (C.row[keep], C.col[keep])), shape=A_c.shape)
        nz = np.diff(A_c.indptr) > 0
        self.opt_rows = cand[nz]
        self._row_pos = -np.ones(A_og.shape[0], dtype=np.int64)
        self._row_pos[self.opt_rows] = np.arange(len(self.opt_rows))
        self.A_opt = A_c[nz]
        self.A_full_opt = A_og[self.opt_rows]   # for the truncation correction
        self._smoothness = self._smoothness_matrices()

    def _smoothness_matrices(self):
        """Neighbouring beamlets in the beam's-eye view, as in PortPy's get_smoothness_matrix."""
        n = self.A.shape[1]
        rows_x, rows_y = [], []
        n_rows = n_cols = 0
        w = self.bixel_width
        for b in np.unique(self.beam_index):
            idx = np.flatnonzero(self.beam_index == b)
            pos = np.round(self.bev_xz[idx] / w).astype(int)
            lookup = {tuple(p): j for p, j in zip(pos, idx)}
            n_cols += len(np.unique(pos[:, 0]))
            n_rows += len(np.unique(pos[:, 1]))
            for (px, pz), j in lookup.items():
                if (px + 1, pz) in lookup:
                    rows_x.append((j, lookup[(px + 1, pz)]))
                if (px, pz + 1) in lookup:
                    rows_y.append((j, lookup[(px, pz + 1)]))

        def mat(pairs):
            if not pairs:
                return sp.csr_matrix((0, n))
            r = np.repeat(np.arange(len(pairs)), 2)
            c = np.array(pairs).ravel()
            v = np.tile([1.0, -1.0], len(pairs))
            return sp.csr_matrix((v, (r, c)), shape=(len(pairs), n))
        return mat(rows_x), mat(rows_y), max(n_rows, 1), max(n_cols, 1)

    # ----------------------------------------------------------------- interface
    def structure_names(self) -> list[str]:
        return list(self.masks)

    def objectives(self) -> list[Objective]:
        return copy.deepcopy(self._objectives)

    def _build_cvxpy(self, weights: dict[str, float], scale: np.ndarray, margins: dict | None = None):
        """CVXPY problem for the given weights, with the optimizer matrix rows scaled by
        `scale` (truncation correction). Plain constants, no Parameters: CVXPY's
        parameter handling is far slower than recompiling for a matrix this size."""
        import cvxpy as cp
        n = self.A.shape[1]
        x = cp.Variable(n, nonneg=True)
        d = cp.Variable(len(self.opt_rows))
        cons = [d == sp.diags(scale) @ self.A_opt @ x]
        terms = []
        for o in self._objectives:
            w = float(weights.get(o.id, o.weight))
            if o.type == "smoothness-quadratic":
                Qx, Qy, nr, nc = self._smoothness
                terms.append(w * (0.6 / nc * cp.sum_squares(Qx @ x) + 0.4 / nr * cp.sum_squares(Qy @ x)))
                continue
            all_vox = self.vox_og[o.structure]
            rows = self._row_pos[all_vox]
            rows = rows[rows >= 0]
            nS = len(all_vox)
            if len(rows) == 0:
                continue
            ds = d[rows]
            if o.type == "quadratic":
                terms.append(w / nS * cp.sum_squares(ds))
                continue
            D = o.extra["dose_gy"] / self.n_fx
            if o.type == "quadratic-overdose":
                terms.append(w / nS * cp.sum_squares(cp.pos(ds - D)))
            elif o.type == "quadratic-underdose":
                under = cp.pos(D - ds)
                terms.append(w / nS * cp.sum_squares(under))
                # voxels with no dose at all are underdosed by D each (constant, not optimizable)
            elif o.type == "linear-overdose":
                terms.append(w / nS * cp.sum(cp.pos(ds - D)))
            elif o.type == "linear-underdose":
                terms.append(w / nS * cp.sum(cp.pos(D - ds)))
            else:
                raise ValueError(f"objective type {o.type} not supported")
        dmax = np.full(len(self.opt_rows), np.inf)
        margins = margins or {}
        for ci, (kind, s, lim) in enumerate(self._constraints):
            # optimizer-side limit: a small buffer below the clinical limit, plus any
            # tightening where the full dose still overshot (see solve)
            lim = lim * (1.0 - self.constraint_buffer_frac) - margins.get(ci, 0.0) * self.n_fx
            rows = self._row_pos[self.vox_og[s]]
            rows = rows[rows >= 0]
            if kind == "max_dose":
                dmax[rows] = np.minimum(dmax[rows], lim / self.n_fx)
            elif kind == "mean_dose" and len(rows):
                cons.append(cp.sum(d[rows]) / len(self.vox_og[s]) <= lim / self.n_fx)
        fin = np.isfinite(dmax)
        if fin.any():
            cons.append(d[np.flatnonzero(fin)] <= dmax[fin])
        return cp.Problem(cp.Minimize(cp.sum(terms)), cons), x

    def solve(self, weights: dict[str, float]) -> SolveResult:
        """Solve on the truncated matrix, then re-solve with every voxel's dose scaled by
        full / truncated dose at the previous solution. The left-out scatter is roughly
        proportional to the fluence, so this converges in one or two passes.

        The hard constraints hold for the corrected optimizer dose, which is close to but
        not equal to the full-matrix dose that is reported (the scale is one pass stale,
        and SCS satisfies constraints only to its tolerance). A constraint that the full
        dose still exceeds is therefore tightened by the overshoot and the problem is
        re-solved, up to `constraint_repair_passes` times. Without this, a hard limit such
        as cord Dmax <= 50 Gy can end up a fraction of a Gy over, and no objective weight
        can move it back."""
        t0 = time.perf_counter()
        try:
            scale = np.ones(len(self.opt_rows))
            info, margins, repairs = [], {}, []
            n_pass = 1 + self.correction_iterations
            it = 0
            while True:
                prob, x = self._build_cvxpy(weights, scale, margins)
                prob.solve(solver=self.solver, verbose=self.verbose, **self.solver_kwargs)
                if x.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
                    return SolveResult("failed", time.perf_counter() - t0, None,
                                       f"solver status {prob.status} (pass {it})")
                xv = np.maximum(np.asarray(x.value, float), 0.0)
                full = self.A_full_opt @ xv
                trunc = self.A_opt @ xv
                info.append(float(np.abs(full - scale * trunc).max() * self.n_fx))
                ok = trunc > 1e-9 * max(trunc.max(), 1e-12)
                s = np.ones_like(trunc)
                s[ok] = np.clip(full[ok] / trunc[ok], 1.0, 5.0)
                scale = s
                it += 1
                if it < n_pass:
                    continue
                over = self._constraint_overshoot(xv)
                if not over or it >= n_pass + self.constraint_repair_passes:
                    break
                for ci, excess in over.items():      # per fraction; 20 % extra to settle
                    margins[ci] = margins.get(ci, 0.0) + 1.2 * excess / self.n_fx
                repairs.append({self._constraints[ci][1] + ":" + self._constraints[ci][0]:
                                round(e, 3) for ci, e in over.items()})
            dose = np.asarray(self.A @ xv).ravel() * self.n_fx   # total dose [Gy], all voxels
            dose_og = dose if self.A_og is self.A else np.asarray(self.A_og @ xv).ravel() * self.n_fx
            msg = "" if prob.status == "optimal" else prob.status
            return SolveResult("optimal", time.perf_counter() - t0, message=msg,
                               handle={"x": xv, "dose": dose, "dose_og": dose_og, "objective": float(prob.value),
                                       "max_dose_mismatch_gy_per_pass": [round(v, 2) for v in info],
                                       "constraint_repairs_gy": repairs,
                                       "constraint_overshoot_gy": {
                                           self._constraints[ci][1] + ":" + self._constraints[ci][0]:
                                           round(e, 3)
                                           for ci, e in self._constraint_overshoot(xv, 0.0).items()}})
        except Exception as exc:
            return SolveResult("failed", time.perf_counter() - t0, None, repr(exc))

    def _constraint_overshoot(self, xv: np.ndarray, tol_gy: float = 0.05) -> dict[int, float]:
        """Hard constraints the full-matrix dose exceeds by more than `tol_gy` (total dose),
        as {index: excess in total Gy}."""
        out = {}
        # on the optimization grid: with a block grid (Monte Carlo matrix) a single fine voxel's
        # maximum is noise, and no weight could bring it under a hard limit
        full = np.asarray(self.A_og @ xv).ravel()
        for ci, (kind, s, lim) in enumerate(self._constraints):
            dv = full[self.vox_og[s]]
            val = dv.max() if kind == "max_dose" else dv.sum() / len(self.vox_og[s])
            excess = (val - lim / self.n_fx) * self.n_fx
            if excess > tol_gy:
                out[ci] = float(excess)
        return out

    def _struct_dose(self, result: SolveResult, structure: str) -> np.ndarray:
        """Dose of a structure's voxels. With an optimization block grid, metrics (scorecard,
        DVH) are read on the blocks: on a CT-resolution Monte Carlo grid single voxels carry
        several percent of noise, which a block of ~50 voxels averages out. Figures use the
        full grid (dose_cube)."""
        if structure not in self.vox:
            raise KeyError(f"no structure {structure}")
        if self.A_og is not self.A:
            og = result.handle.get("dose_og")
            if og is None:                       # e.g. the reference RTDOSE
                og = self._to_blocks(result.handle["dose"])
                result.handle["dose_og"] = og
            return og[self.vox_og[structure]]
        return result.handle["dose"][self.vox[structure]]

    def _to_blocks(self, dose: np.ndarray) -> np.ndarray:
        """Block means of a full-grid dose, on the optimization grid."""
        return np.bincount(self._cidx, weights=dose, minlength=len(self._count)) / self._count

    def metric(self, result, kind, structure, param=None) -> float:
        d = self._struct_dose(result, structure)
        if d.size == 0:
            return float("nan")
        if kind == "D":
            return dose_at_volume(d, param)
        if kind == "V":
            return volume_at_dose(d, param)
        if kind == "mean":
            return float(d.mean())
        if kind == "max":
            return float(d.max())
        raise ValueError(f"unknown metric kind {kind}")

    def dvh(self, result, structure, n_points=200):
        try:
            return cumulative_dvh(self._struct_dose(result, structure), n_points=n_points,
                                  max_dose=self.rx_gy * 1.3)
        except KeyError:
            return None

    # --------------------------------------------------------------- extras
    def reference_result(self) -> SolveResult | None:
        """The RTDOSE that came with the DICOM (e.g. PortPy's ECHO benchmark plan, computed
        in Eclipse), wrapped like a solve result so metrics, DVH and figures work on it."""
        if self.reference_dose is None:
            return None
        return SolveResult("reference", 0.0, handle={"dose": self.reference_dose,
                                                     "x": np.zeros(self.A.shape[1])})

    def dose_cube(self, result: SolveResult) -> np.ndarray:
        """Total dose [Gy] on the dose grid, numpy (z, y, x)."""
        return result.handle["dose"].reshape(self.shape_zyx)

    def describe(self) -> dict[str, Any]:
        return {
            "patient": self.patient_id, "h5": str(self.h5_path), "engine": self.engine,
            "prescription": f"{self.rx_gy} Gy / {self.n_fx} fx",
            "beams_gantry_deg": [float(g) for g in self.gantry],
            "structure_map": self.structure_map,
            "structures": self.structure_names(),
            "influence_matrix_shape": tuple(self.A.shape), "optimized_rows": len(self.opt_rows),
            "optimization_block_voxels": list(self.block),
            "objectives": [(o.id, o.weight, o.tunable) for o in self._objectives],
            "constraints": self._constraints, "notes": self.notes,
        }
