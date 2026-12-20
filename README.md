# dose-engines

This repository holds the code that compares open-source photon dose engines against PortPy, which uses the Eclipse AAA influence matrices, for lung IMRT. It covers the plan, beamlets and CT grid shared by all engines, the calibration that puts them on a common scale, and the scripts that run every patient on a Mac or on UHeM's Altay cluster.

Research use only. Not for clinical use.

## Engines compared

| Engine | Code | Where it runs |
|---|---|---|
| PortPy (Eclipse AAA): the reference | its own `inf_matrix_full`, upsampled to the CT voxels by trilinear interpolation (`rt_agent/dicom/ct_grid.py`) | – |
| matRad pencil beam (pyRadPlan 0.8.0) | `rt_agent/dicom/ct_grid.py` (`PyRadPlanCTGrid`) | `.venv` |
| OpenTPS collapsed cone, beam model tuned on Lung_Patient_51's open fields | `scripts/opentps_*.py`, engine sources in `external/ccc_tuned/` | `external/otps-venv` |
| matRad Monte Carlo (pyRadMC, branch `feat/dij-stochastic-truncation`, commit `acdd432`) | `scripts/mc_portpy_plan.py`, `mc/rt_agent/dicom/mc_engine.py` | `.venv` |

## The comparison

Every engine gets the same inputs:

- **Plan:** the same plan, with PortPy's own beamlets of 2.5 × 5 mm and the same beamlet weights.
- **CT voxels:** the same DICOM CT voxels inside PortPy's calculation box.
- **Calibration:** one global factor per engine and patient, fitted by least squares on the open fields (every beamlet at weight 1) over the voxels above 20 % of PortPy's maximum. Each engine's dose is kept only where PortPy's beam has dose. The same factor is applied to the plan.
- **Scoring:**
  - 3D gamma at 3 %/3 mm and 2 %/2 mm.
  - Organ metrics at ±1 Gy: D95 for targets, Dmax for serial organs, mean dose for parallel organs.
  - 10 repetitions of 10 random CT slices each.

The analysis is in `update meeting/full patients/`:

- `engines_vs_portpy.py` runs one patient.
- `summary_all_patients.py` builds the workbook across all patients.

## Layout

```
rt_agent/                 Python package: DICOM import, CT grid, pyRadPlan dose engine, planning backends, agent
scripts/                  pipeline steps (compare_dose_matrices, ct_grid_plan, opentps_*, mc_portpy_plan,
                          full_patients_mac.py = every step for every patient, resumable)
config/                   protocols, scorecards, dose-engine settings
hpc/                      UHeM Altay (Slurm): setup, download, one array task per patient, push/pull helpers
external/ccc_tuned/       OpenTPS CCC_DoseEngine C++ sources (tuned build; OpenTPS is Apache-2.0)
mc/                       the rt_agent tree with the Monte Carlo engine (mc_engine.py); pass it as --code
update meeting/full patients/   the comparison and the cross-patient summary
```

## Running

### Mac

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pip install "pyRadMC[warp] @ git+https://github.com/e0404/pyRadMC.git@acdd432"
caffeinate -i .venv/bin/python scripts/full_patients_mac.py --patients Lung_Patient_51
```

### Altay (UHeM)

`hpc/README_UHEM.md` covers this. In short, run `hpc/1_setup.sh`, then `hpc/2_download.py`, then `hpc/3_submit.sh`. Each patient runs as one `rt_patient` array task.

### Large patients (memory)

These switches make the matRad dose on the CT voxels fit in less memory. They give the same result.

```
RT_CTGRID_CROP=1        crop the CT to the compared voxels (densities outside are ignored anyway)
RT_RAYTRACE_BATCH=10000 trace the rays in batches
```

## Data

Patient data is not in this repository: the PortPy dataset (Hugging Face `PortPy-Project/PortPy_Dataset`), DICOM, influence matrices and results are excluded by `.gitignore`.
