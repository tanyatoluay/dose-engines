"""Figures of a DICOM-backend plan: dose heatmaps on the CT, DVH, fluence maps.

    from rt_agent.visualize import save_plan_figures
    paths = save_plan_figures(backend, result, "results/my_plan")

Dose is shown as a sequential colour wash (default 'inferno', perceptually
uniform) over the grey CT, hidden below 10 % of the prescription, with the 95 %
isodose line and structure contours. Pass cmap="jet" for the usual TPS look.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# One fixed colour per structure (reference categorical palette, fixed order).
STRUCT_COLORS = {
    "PTV": "#2a78d6", "CORD": "#eb6834", "ESOPHAGUS": "#1baf7a", "HEART": "#e87ba4",
    "LUNGS_NOT_GTV": "#eda100", "GTV": "#6250d6", "LUNG_L": "#eda100", "LUNG_R": "#eda100",
}
DEFAULT_STRUCTS = ["PTV", "CORD", "ESOPHAGUS", "HEART", "LUNGS_NOT_GTV"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


class _Geom:
    """CT and dose-grid geometry in patient coordinates (voxel centres, mm)."""

    def __init__(self, h5: Path, backend):
        with h5py.File(h5, "r") as f:
            self.ct = f["ct/hu"][:]
            self.ct_o = np.asarray(f["ct"].attrs["origin_xyz_mm"], float)
            self.ct_s = np.asarray(f["ct"].attrs["spacing_xyz_mm"], float)
            smap = backend.structure_map
            self.ct_masks = {}
            for canon, roi in smap.items():
                if roi in f["structures"]:
                    self.ct_masks[canon] = f["structures"][roi]["mask_ct"]
            # LUNGS_NOT_GTV on the CT grid, for smooth contours
            if "LUNG_L" in self.ct_masks and "LUNG_R" in self.ct_masks:
                m = self.ct_masks["LUNG_L"][:].astype(bool) | self.ct_masks["LUNG_R"][:].astype(bool)
                if "GTV" in self.ct_masks:
                    m &= ~self.ct_masks["GTV"][:].astype(bool)
                self.ct_masks["LUNGS_NOT_GTV"] = m
            self.ct_masks = {k: np.asarray(v[:]).astype(bool) for k, v in self.ct_masks.items()}
        self.d_o, self.d_s = backend.origin_xyz, backend.spacing_xyz
        self.backend = backend

    @staticmethod
    def extent(o, s, n, flip=False):
        lo, hi = o - s / 2, o + (n - 0.5) * s
        return (hi, lo) if flip else (lo, hi)

    def ct_index(self, axis: int, world: float) -> int:
        n = self.ct.shape[::-1][axis]
        return int(np.clip(round((world - self.ct_o[axis]) / self.ct_s[axis]), 0, n - 1))

    def dose_index(self, axis: int, world: float, shape_zyx) -> int:
        n = shape_zyx[::-1][axis]
        return int(np.clip(round((world - self.d_o[axis]) / self.d_s[axis]), 0, n - 1))


def _slice(vol, view, i):
    return vol[i] if view == "axial" else vol[:, i, :] if view == "coronal" else vol[:, :, i]


def _extents(o, s, shape_zyx, view):
    nz, ny, nx = shape_zyx
    ex = _Geom.extent
    if view == "axial":     # x right, y (posterior) down
        return (*ex(o[0], s[0], nx), *ex(o[1], s[1], ny, flip=True)), "upper"
    if view == "coronal":   # x right, z (superior) up
        return (*ex(o[0], s[0], nx), *ex(o[2], s[2], nz)), "lower"
    return (*ex(o[1], s[1], ny), *ex(o[2], s[2], nz)), "lower"   # sagittal: y right, z up


_AXIS = {"axial": 2, "coronal": 1, "sagittal": 0}   # world axis held fixed per view


def _draw(ax, g: _Geom, dose, view, world, rx, structs, cmap, vmax, show_legend=False):
    a = _AXIS[view]
    ext, org = _extents(g.ct_o, g.ct_s, g.ct.shape, view)
    ci = g.ct_index(a, world)
    ax.imshow(_slice(g.ct, view, ci), cmap="gray", vmin=-1000, vmax=400, extent=ext, origin=org,
              interpolation="bilinear", aspect="equal")
    dext, dorg = _extents(g.d_o, g.d_s, dose.shape, view)
    di = g.dose_index(a, world, dose.shape)
    dslice = _slice(dose, view, di)
    shown = np.ma.masked_less(dslice, 0.10 * rx)
    body = g.backend.masks.get("BODY")
    if body is not None:                      # no dose wash over air / couch
        shown = np.ma.masked_where(~_slice(body, view, di).astype(bool), shown)
    im = ax.imshow(shown, cmap=cmap, vmin=0, vmax=vmax, alpha=0.6, extent=dext, origin=dorg,
                   interpolation="bilinear", aspect="equal")
    if (dslice >= 0.95 * rx).any():
        ax.contour(dslice, levels=[0.95 * rx], colors="white", linewidths=1.2, linestyles="--",
                   extent=dext, origin=dorg)
    for s in structs:
        m = g.ct_masks.get(s)
        if m is not None:
            sl, e, o_ = _slice(m, view, ci), ext, org
        elif s in g.backend.masks:
            sl, e, o_ = _slice(g.backend.masks[s], view, di), dext, dorg
        else:
            continue
        if sl.any():
            ax.contour(sl.astype(float), levels=[0.5], colors=STRUCT_COLORS.get(s, "#6250d6"),
                       linewidths=1.6, extent=e, origin=o_)
    ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    return im


def _target_center(backend, structure="PTV"):
    idx = backend.vox[structure]
    zyx = np.array(np.unravel_index(idx, backend.shape_zyx)).T.mean(0)
    return backend.origin_xyz + zyx[::-1] * backend.spacing_xyz


def _legend_handles(structs, backend):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=STRUCT_COLORS.get(s, "#6250d6"), lw=2, label=s) for s in structs if s in backend.vox]
    h.append(Line2D([], [], color="white", lw=1.2, ls="--", label="95% isodose"))
    return h


def plot_dose_views(backend, result, out_png, structs=DEFAULT_STRUCTS, cmap="inferno", title=""):
    """Axial / coronal / sagittal dose heatmaps through the target centre."""
    g = _Geom(backend.h5_path, backend)
    dose = backend.dose_cube(result)
    rx = backend.rx_gy
    vmax = max(rx * 1.15, float(dose.max()))
    c = _target_center(backend)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), facecolor="#1a1a19")
    names = {"axial": f"Axial  z = {c[2]:.0f} mm", "coronal": f"Coronal  y = {c[1]:.0f} mm",
             "sagittal": f"Sagittal  x = {c[0]:.0f} mm"}
    for ax, view in zip(axes, ["axial", "coronal", "sagittal"]):
        im = _draw(ax, g, dose, view, c[_AXIS[view]], rx, structs, cmap, vmax)
        ax.set_title(names[view], color="#f0efec", fontsize=11)
        ax.set_facecolor("#1a1a19")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
    cb.set_label("Total dose [Gy]", color="#f0efec"); cb.ax.tick_params(colors="#c3c2b7")
    cb.outline.set_visible(False)
    leg = fig.legend(handles=_legend_handles(structs, backend), loc="lower center", ncol=7, frameon=False,
                     labelcolor="#f0efec", fontsize=10)
    leg.set_in_layout(False)
    fig.suptitle(title or f"{backend.patient_id}: dose distribution ({rx:g} Gy / {backend.n_fx} fx)",
                 color="#f0efec", fontsize=13)
    fig.savefig(out_png, dpi=130, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return out_png


def plot_axial_montage(backend, result, out_png, n=12, structs=DEFAULT_STRUCTS, cmap="inferno"):
    """Axial slices spread over the target, plus 2 cm above and below."""
    g = _Geom(backend.h5_path, backend)
    dose = backend.dose_cube(result)
    rx = backend.rx_gy
    vmax = max(rx * 1.15, float(dose.max()))
    zs = np.unravel_index(backend.vox["PTV"], backend.shape_zyx)[0]
    z_lo = backend.origin_xyz[2] + zs.min() * backend.spacing_xyz[2] - 20
    z_hi = backend.origin_xyz[2] + zs.max() * backend.spacing_xyz[2] + 20
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.6 * rows), facecolor="#1a1a19")
    for ax, z in zip(axes.ravel(), np.linspace(z_lo, z_hi, n)):
        im = _draw(ax, g, dose, "axial", z, rx, structs, cmap, vmax)
        ax.set_title(f"z = {z:.0f} mm", color="#f0efec", fontsize=9)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("Total dose [Gy]", color="#f0efec"); cb.ax.tick_params(colors="#c3c2b7")
    cb.outline.set_visible(False)
    fig.suptitle(f"{backend.patient_id}: axial dose slices", color="#f0efec", fontsize=13)
    fig.savefig(out_png, dpi=110, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return out_png


def plot_dvh(backend, result, out_png, structs=DEFAULT_STRUCTS, compare=None):
    """Cumulative DVH. `compare`: optional (label, result) drawn dashed for comparison."""
    fig, ax = plt.subplots(figsize=(8, 5))
    top = backend.rx_gy * 1.2
    labels = []
    for s in structs:
        if s not in backend.vox:
            continue
        col = STRUCT_COLORS.get(s, "#6250d6")
        for res, ls in [(result, "-")] + ([(compare[1], "--")] if compare else []):
            dg, vol = backend.dvh(res, s, n_points=300)
            ax.plot(dg, vol, color=col, lw=2, ls=ls)
        dg, vol = backend.dvh(result, s, n_points=300)
        above = np.flatnonzero(vol >= 20)
        k = int(above[-1]) if len(above) else 0
        if dg[k] > 0.03 * top:      # curves that collapse at 0 Gy are named by the legend only
            labels.append([s, float(dg[k]), float(vol[k])])
    # direct labels where each curve last crosses 20 % volume, nudged apart if they collide
    labels.sort(key=lambda t: t[1])
    placed = []
    for s, xk, yk in labels:
        ty = yk + 3
        while any(abs(xk - px) < 0.12 * top and abs(ty - py) < 6 for px, py in placed):
            ty += 6
        placed.append((xk, ty))
        ax.annotate(s, (xk, yk), xytext=(xk + 0.01 * top, ty), fontsize=9, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6) if ty - yk > 4 else None)
    ax.axvline(backend.rx_gy, color=INK2, lw=1, ls=":")
    ax.text(backend.rx_gy + 0.5, 3, f"Rx {backend.rx_gy:g} Gy", ha="left", va="bottom", fontsize=9, color=INK2)
    ax.set_xlim(0, top); ax.set_ylim(0, 105)
    ax.set_xlabel("Dose [Gy]", color=INK2); ax.set_ylabel("Volume [%]", color=INK2)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color(GRID)
    ax.tick_params(colors=INK2)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=STRUCT_COLORS.get(s, "#6250d6"), lw=2, label=s) for s in structs if s in backend.vox]
    if compare:
        h += [Line2D([], [], color=INK2, lw=2, label="this plan"),
              Line2D([], [], color=INK2, lw=2, ls="--", label=compare[0])]
    ax.legend(handles=h, frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncol=min(len(h), 5))
    ax.set_title(f"{backend.patient_id}: dose-volume histogram", color=INK, loc="left")
    fig.tight_layout(); fig.savefig(out_png, dpi=130, bbox_inches="tight"); plt.close(fig)
    return out_png


def plot_fluence(backend, result, out_png):
    """Optimal beamlet intensities per beam, in the beam's-eye view."""
    x = result.handle["x"]
    beams = np.unique(backend.beam_index)
    cols = min(4, len(beams))
    rows = int(np.ceil(len(beams) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.3 * rows), squeeze=False)
    w = backend.bixel_width
    vmax = float(x.max()) or 1.0
    for ax, b in zip(axes.ravel(), beams):
        idx = np.flatnonzero(backend.beam_index == b)
        p = np.round(backend.bev_xz[idx] / w).astype(int)
        p -= p.min(0)
        img = np.full(p.max(0) + 1, np.nan)
        img[p[:, 0], p[:, 1]] = x[idx]
        im = ax.imshow(img.T, cmap="Blues", vmin=0, vmax=vmax, origin="lower", interpolation="nearest")
        ax.set_title(f"Gantry {backend.gantry[b]:.0f}°", fontsize=10, color=INK)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.ravel()[len(beams):]:
        ax.axis("off")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Beamlet intensity (relative)", color=INK2); cb.outline.set_visible(False)
    fig.suptitle(f"{backend.patient_id}: optimal fluence maps ({w:g} mm beamlets)", color=INK)
    fig.savefig(out_png, dpi=120, bbox_inches="tight"); plt.close(fig)
    return out_png


def save_plan_figures(backend, result, out_dir, structs=DEFAULT_STRUCTS, cmap="inferno",
                      compare=None, prefix="") -> dict[str, str]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    return {
        "dose_views": str(plot_dose_views(backend, result, out / f"{prefix}dose_views.png", structs, cmap)),
        "axial_montage": str(plot_axial_montage(backend, result, out / f"{prefix}dose_axial_montage.png",
                                                structs=structs, cmap=cmap)),
        "dvh": str(plot_dvh(backend, result, out / f"{prefix}dvh.png", structs, compare)),
        "fluence": str(plot_fluence(backend, result, out / f"{prefix}fluence.png")),
    }


def save_dose_h5(backend, result, out_h5):
    """Write the 3D dose (and its grid) to an H5 file for external tools."""
    with h5py.File(out_h5, "w") as f:
        f.create_dataset("dose_gy", data=backend.dose_cube(result).astype(np.float32), compression="gzip")
        f.attrs["origin_xyz_mm"] = backend.origin_xyz
        f.attrs["spacing_xyz_mm"] = backend.spacing_xyz
        f.attrs["axes"] = "z, y, x (DICOM patient coordinates, voxel centres)"
        f.create_dataset("beamlet_intensity", data=result.handle["x"])
    return out_h5
