# Photon dose engine benchmarking

**A research pipeline for benchmarking three open-source photon dose engines against Eclipse AAA influence matrices from PortPy for lung IMRT.**

This repository provides a reproducible pipeline for comparing dose calculations on a common patient-specific CT grid. It separates plan optimisation, dose recalculation, dose-scale calibration and evaluation so that the engines can be compared using the same beamlet geometry and plan weights.

> **Scope:** This is a research benchmarking workflow, not a clinically commissioned treatment planning system.

## Overview

| Reference | Recalculation engines | Treatment site | Evaluation |
| :--- | :--- | :--- | :--- |
| Eclipse AAA (PortPy) | matRad PB · OpenTPS CCC · matRad MC | Lung IMRT | 3D gamma, organ dose metrics, slice-level sensitivity |

## 1. End-to-end workflow

A single plan is optimised per patient using the default protocol objective weights. The resulting fluence is mapped from the matRad 5 × 5 mm bixels onto PortPy’s 2.5 × 5 mm beamlets. The mapped weights are then reused by all engines, including the Eclipse AAA reference. The comparison pipeline uses fixed weights; it does not invoke an LLM or reoptimise a separate plan for each engine.

```mermaid
flowchart TD
    A["PortPy patient data<br/>CT · structures · planner beams · AAA matrices"]:::input
    A --> B["Export DICOM<br/>CT · RTSTRUCT · RTPLAN"]:::prep
    B --> O["Build 5 mm pyRadPlan planning matrix<br/>and calculate open-field doses"]:::prep
    O --> P["Optimise once using default protocol objectives"]:::prep
    P --> W["Map fluence to PortPy beamlets<br/>2.5 × 5 mm · fixed plan weights"]:::prep
    A --> R["Eclipse AAA<br/>Untruncated influence matrices"]:::reference
    W --> R
    W --> PB["matRad PB<br/>Two square sub-rays per beamlet"]:::engine
    W --> CC["OpenTPS CCC<br/>One rectangular beamlet"]:::engine
    W --> MC["matRad MC<br/>Weighted-aperture transport"]:::engine
    R --> I["Interpolate reference dose<br/>to the native DICOM CT grid"]:::reference
    PB --> C["Final common calibration<br/>Open fields → scale factor per engine"]:::cal
    CC --> C
    MC --> C
    O -.-> C
    I --> E["Compare aligned<br/>whole-treatment dose volumes in Gy"]:::eval
    C --> E
    E --> F["Gamma · organ metrics · slice sensitivity<br/>Workbooks, JSON summaries and figures"]:::output

    classDef input fill:#E5EAF1,stroke:#52667C,color:#142638,stroke-width:1.5px
    classDef prep fill:#E7F0FC,stroke:#3567AA,color:#15365E
    classDef reference fill:#FFF1D6,stroke:#B77A1E,color:#74490D,stroke-width:1.5px
    classDef engine fill:#DBF3F1,stroke:#21817C,color:#124B48,stroke-width:1.5px
    classDef cal fill:#F0E7FA,stroke:#8457B2,color:#4F2B74
    classDef eval fill:#EDF2F7,stroke:#60768A,color:#253C50
    classDef output fill:#DCF2E1,stroke:#397D53,color:#225032,stroke-width:1.5px
```

### Dose engines

| Engine | Calculation method | Approximate runtime | Characteristics |
| :--- | :--- | :--- | :--- |
| **PortPy / Eclipse AAA** (reference) | Precomputed Analytical Anisotropic Algorithm influence matrix (`inf_matrix_full`) | Precomputed | Available within the PortPy dose box on its original grid |
| **matRad pencil beam (PB)** / pyRadPlan | SVD-decomposed pencil-beam kernels along each ray; pyRadPlan 0.8.0 | Minutes | Photon-kernel attenuation fixed at 0.0049 mm⁻¹ (fitted using Lung_Patient_3); approximate lateral scatter |
| **OpenTPS collapsed cone (CCC)** | TERMA distributed along cone directions using density-scaled point kernels | Hours | More detailed modelling of heterogeneous tissue; beam model tuned on Lung_Patient_51 open fields and then frozen |
| **matRad Monte Carlo (MC)** / pyRadMC | Photon and electron particle histories in density-scaled water, using a 6 MV spectrum | About 1 hour on CPU | Stochastic transport using the CPU Warp backend; dose uncertainty is estimated from histories and reported separately |

Runtime is indicative and depends on the patient, hardware and calculation settings. The benchmark uses Eclipse AAA as a comparison reference, not as an absolute ground truth. OpenTPS runs in a separate Python 3.12 environment (`external/otps-venv`); pyRadPlan and pyRadMC run in the main environment (`.venv`). pyRadMC is pinned to commit `acdd432`.

## 2. Common geometry and dose grids

The three grid resolutions serve different purposes. Plan optimisation runs on a coarser grid, whereas dose recalculation and comparison use each patient's own DICOM CT voxel centres.

```mermaid
flowchart TD
    A["DICOM geometry<br/>Physical voxel centres and RTPLAN isocentre"]:::input
    A --> P["Planning grid: 5 × 5 × 5 mm<br/>Optimisation bixels: 5 × 5 mm"]:::prep
    P --> F["Map optimised fluence<br/>Area-average onto 2.5 × 5 mm PortPy beamlets"]:::prep
    F --> PB["matRad PB<br/>Two 2.5 × 2.5 mm square rays per beamlet"]:::engine
    F --> OT["OpenTPS CCC<br/>1 × 2.5 × 5 mm rectangular beamlet"]:::engine
    F --> MC["matRad MC<br/>1 × 2.5 × 5 mm rectangular aperture"]:::engine
    F --> R["PortPy AAA<br/>2.93 × 2.93 × 3 mm dose grid"]:::reference
    R --> I["Trilinear interpolation<br/>by physical position"]:::reference
    PB --> G["Direct scoring on CT grid"]:::engine
    OT --> G
    MC --> G
    G --> H["Native DICOM CT voxels within PortPy dose box<br/>e.g. 0.98 × 0.98 × 3 mm"]:::common
    I --> H
    A -.-> H

    classDef input fill:#E5EAF1,stroke:#52667C,color:#142638
    classDef reference fill:#FFF1D6,stroke:#B77A1E,color:#74490D
    classDef prep fill:#E7F0FC,stroke:#3567AA,color:#15365E
    classDef engine fill:#DBF3F1,stroke:#21817C,color:#124B48
    classDef common fill:#EDE7FA,stroke:#8457B2,color:#4F2B74,stroke-width:2px
```

| Quantity | Resolution / convention |
| :--- | :--- |
| PortPy reference dose | 2.93 × 2.93 × 3 mm |
| matRad optimisation dose grid | 5 × 5 × 5 mm |
| matRad optimisation bixels | 5 × 5 mm |
| Beamlet size | 2.5 × 5 mm |
| Final comparison grid | Native patient-specific DICOM CT grid; e.g. 0.98 × 0.98 × 3 mm |

[ct_grid.py](rt_agent/dicom/ct_grid.py) implements physical-coordinate interpolation, beamlet-to-ray mapping and direct pencil-beam calculation. [ct_grid_plan.py](scripts/ct_grid_plan.py) maps plan fluence using the area overlap between the original bixels and PortPy beamlets. Interpolation aligns the reference dose to the CT grid but does not increase its underlying spatial resolution. Each engine scores the same comparison voxel locations; transport and beamlet representations remain engine-specific.

## 3. Open-field dose calibration

Each engine is calibrated independently for each patient. Calibration uses open-field doses rather than the optimised plan, so the plan dose is not used to fit its own scale factor.

```mermaid
flowchart TD
    A["Same patient, beam geometry and CT voxels"]:::input
    A --> O["Open fields: every beamlet weight = 1"]:::prep
    A --> P["Plan fields: fixed optimised weights"]:::prep
    O --> R["PortPy open dose<br/>Sum over beams"]:::reference
    O --> E["Raw engine open dose<br/>Per beam"]:::engine
    E --> M["Mask each beam where<br/>PortPy open dose is zero; sum beams"]:::cal
    M --> T["Fit on voxels where summed<br/>PortPy open dose exceeds 20% of its max"]:::cal
    R --> T
    T --> S["Least-squares scale k for this engine<br/>One scalar per patient"]:::cal
    P --> Q["Raw engine plan dose<br/>Mask each beam using PortPy plan support"]:::engine
    Q --> K["Sum beams and multiply<br/>by k / k_PB × number of fractions"]:::cal
    S --> K
    K --> D["Whole-treatment plan dose in Gy"]:::output

    classDef input fill:#E5EAF1,stroke:#52667C,color:#142638
    classDef prep fill:#E7F0FC,stroke:#3567AA,color:#15365E
    classDef reference fill:#FFF1D6,stroke:#B77A1E,color:#74490D
    classDef engine fill:#DBF3F1,stroke:#21817C,color:#124B48
    classDef cal fill:#F0E7FA,stroke:#8457B2,color:#4F2B74
    classDef output fill:#DCF2E1,stroke:#397D53,color:#225032,stroke-width:1.5px
```

**Calibration rule (implemented in [engines_vs_portpy.py](update%20meeting/full%20patients/engines_vs_portpy.py))**

1. Calculate open-field doses with unit beamlet weights and restrict each engine's open-field dose to the nonzero PortPy support for that beam.
2. Sum the masked open fields over beams.
3. Let `r` be the summed PortPy open dose and `e` the summed, masked engine open dose. Use the fitting mask `M = r > 0.2 * max(r)`.
4. Fit `k = sum(e[M] * r[M]) / sum(e[M]**2)` by least squares.
5. Mask each engine's plan dose using the corresponding PortPy **plan-field** support, sum over beams and multiply by `k / k_PB * n_fractions`, where `k_PB` is the scale saved by the original pyRadPlan open-field run. This places the comparison on the same whole-treatment Gy scale as PortPy.

No separate scale is fitted for individual beams, organs or tissue types. The 20% threshold is for scale fitting, not a mask on the final plan evaluation. The scalar does not correct spatial errors; the dose-support restriction is a separate operation that excludes dose outside the corresponding reference beam support.

### Beam-model tuning versus per-patient calibration

| Engine | Model settings used in the benchmark |
| :--- | :--- |
| matRad PB | Fixed kernel attenuation of 0.0049 mm⁻¹, fitted to PortPy depth dose on Lung_Patient_3 |
| OpenTPS CCC | Beam model tuned using Lung_Patient_51 open fields, then frozen |
| matRad MC | 6 MV Ali-Rogers Varian spectrum, CPU Warp transport with analytic water cross sections at CT density |

The model tuning cases are not independent hold-out cases for their respective engines (Patient 3 for pencil beam; Patient 51 for OpenTPS). Every patient still receives the final common open-field calibration. Consequently, the benchmark evaluates agreement **after calibration and support restriction**, rather than independent absolute-dose accuracy.

The individual engine scripts may use intermediate calibration conventions; the final comparison script reapplies the common convention to the saved dose arrays.

## 4. Evaluation

Each calibrated engine dose is assessed independently against PortPy on the common CT grid.

```mermaid
flowchart TD
    A["PortPy reference dose"]:::reference --> C["Aligned dose volumes + structures"]:::input
    B["Calibrated engine dose"]:::engine --> C
    C --> G["Global 3D gamma<br/>3% / 3 mm · 2% / 2 mm<br/>Above 10% of reference maximum"]:::eval
    C --> M["Full-volume organ metrics<br/>D95 · Dmax · mean dose"]:::eval
    C --> S["Eligible slices: reference max exceeds 10% Rx<br/>10 repetitions × 10 slices · fixed seed"]:::eval
    C --> V["Dose maps<br/>Spatial comparison"]:::eval
    M --> T["Organ-metric agreement<br/>Absolute difference ≤ 1 Gy"]:::cal
    G --> R["Per-patient workbook, JSON summary and figures"]:::output
    T --> R
    S --> L["Per-slice 2D gamma + organ metrics<br/>and metrics across each repetition"]:::eval
    L --> R
    V --> R
    R --> X["Cross-patient summary"]:::output

    classDef reference fill:#FFF1D6,stroke:#B77A1E,color:#74490D
    classDef engine fill:#DBF3F1,stroke:#21817C,color:#124B48
    classDef input fill:#E5EAF1,stroke:#52667C,color:#142638
    classDef eval fill:#E7F0FC,stroke:#3567AA,color:#15365E
    classDef cal fill:#F0E7FA,stroke:#8457B2,color:#4F2B74
    classDef output fill:#DCF2E1,stroke:#397D53,color:#225032,stroke-width:1.5px
```

| Evaluation | Definition |
| :--- | :--- |
| 3D gamma | Global 3%/3 mm and 2%/2 mm; reference voxels above 10% of reference maximum, 1 mm search step |
| Target coverage | D95 (dose received by at least 95% of the target volume) |
| Serial organs | Dmax for structures such as the spinal cord and oesophagus |
| Parallel organs | Mean dose for structures such as the lungs and heart |
| Organ-metric agreement | Absolute engine-to-reference metric difference of at most 1 Gy |
| Slice sensitivity | 10 repetitions of 10 slices sampled without replacement within each repetition (eligible slice maximum > 10% of prescribed dose; seed 20261201) |
| 2D gamma | Slice-level 3%/3 mm, prescription-dose normalisation, 10% prescription-dose cutoff |
| MC uncertainty | Median propagated relative dose uncertainty within BODY voxels where reference dose exceeds 50% of prescription |
| Visual comparison | Dose maps |

The ±1 Gy threshold is the benchmark’s agreement criterion, not a clinical plan-acceptance criterion. Repetitions can overlap and test sensitivity to the chosen slices; they are not independent sample populations and do not replace full-volume evaluation. The comparison script also verifies voxel-index and reference open-field consistency across the saved PB/CCC inputs and CT geometry against DICOM.

## 5. Repository structure

```text
rt_agent/                       DICOM import, CT grid, pyRadPlan, planning backends, agent
scripts/                        Individual pipeline steps and resumable Mac runner
config/                         Protocols, scorecards and dose engine settings
hpc/                            UHeM Altay setup, download, Slurm arrays and file transfer
external/ccc_tuned/             Tuned OpenTPS CCC_DoseEngine C++ sources (Apache-2.0)
mc/                             rt_agent tree with the Monte Carlo engine
update meeting/full patients/   Patient comparisons and cross-patient summaries
```

### Pipeline stages

| Step | Script | Output path |
| :--- | :--- | :--- |
| 1. Download PortPy data | [full_patients_mac.py](scripts/full_patients_mac.py) / [2_download.py](hpc/2_download.py) | `data/data/<P>` |
| 2. Export DICOM | [make_test_dicom.py](scripts/make_test_dicom.py) | `data/dicom/<P>` |
| 3. Calculate PortPy and matRad open fields | [compare_dose_matrices.py](scripts/compare_dose_matrices.py) `--portpy-lattice` | `results/ct_grid/<P>/open_fields_lattice` |
| 4. Calculate PortPy and matRad plan dose | [ct_grid_plan.py](scripts/ct_grid_plan.py) `--portpy-lattice` | `results/ct_grid/<P>/plan_lattice` |
| 5–7. Calculate and compare OpenTPS dose | [opentps_prepare.py](scripts/opentps_prepare.py), [opentps_ccc_dose.py](scripts/opentps_ccc_dose.py), [opentps_compare.py](scripts/opentps_compare.py) | `results/ct_grid/<P>/opentps_tuned` |
| 8. Calculate Monte Carlo plan dose | [mc_portpy_plan.py](scripts/mc_portpy_plan.py) | `results/ct_grid/<P>/plan_mc` |
| 9. Evaluate all engines | [engines_vs_portpy.py](update%20meeting/full%20patients/engines_vs_portpy.py) | `update meeting/full patients/<P>/` |

`<P>` denotes the patient identifier (e.g. `Lung_Patient_51`). The Monte Carlo-specific `mc/` code tree can be selected using `--code`.

## 6. Running the pipeline

**Fresh-clone prerequisite:** The complete runner expects a built OpenTPS CCC engine and the separate OpenTPS environment. The frozen OpenTPS beam model used in the benchmark is included at [results/ct_grid/Lung_Patient_51/opentps_tuning/model_tuned.json](results/ct_grid/Lung_Patient_51/opentps_tuning/model_tuned.json) (dose-mask margin 4 cm, per-beamlet dose cutoff 0.1 %, default spectrum); it is the only tracked file under `results/`. [opentps_tune.py](scripts/opentps_tune.py) provides the model-evaluation and spectrum-fitting utilities used to choose it. The HPC push helper copies the same JSON to the cluster.

### macOS

From the repository root, create the main Python 3.13 environment and install the pinned dependencies. The OpenTPS installation and C++ compilation are separate prerequisites (see [hpc/1_setup.sh](hpc/1_setup.sh) for the Linux build reference).

```bash
python -m venv .venv
.venv/bin/pip install -r hpc/requirements_main.txt
.venv/bin/pip install "pyRadMC[warp] @ git+https://github.com/e0404/pyRadMC.git@acdd432"
```

Run all stages for a patient. The runner is resumable.

```bash
caffeinate -i .venv/bin/python scripts/full_patients_mac.py --patients Lung_Patient_51
```

### UHeM Altay (HPC)

The cluster workflow uses Slurm, with one `rt_patient` array task per patient.

1. Transfer the code and frozen model using [hpc/push_to_uhem.sh](hpc/push_to_uhem.sh).
2. From the cluster login node, submit the setup and download job: `mkdir -p hpc/logs && sbatch hpc/setup_job.slurm`. This builds both environments and the CCC executables and downloads the patient dataset on a compute node.
3. Configure partition, account and resource requests in [hpc/run_patient.slurm](hpc/run_patient.slurm). Run one patient first to check consistency, then submit the patient array via [hpc/3_submit.sh](hpc/3_submit.sh).
4. After patient jobs finish, pull results using [hpc/pull_from_uhem.sh](hpc/pull_from_uhem.sh) or build the cross-patient workbook using [summary_all_patients.py](update%20meeting/full%20patients/summary_all_patients.py).

See [hpc/README_UHEM.md](hpc/README_UHEM.md) for cluster-specific instructions.

### Memory options for large patients

The following settings reduce the memory required for matRad's CT-grid calculation:

```bash
export RT_CTGRID_CROP=1
export RT_RAYTRACE_BATCH=10000
```

- `RT_CTGRID_CROP`: crop the CT to the compared voxels.
- `RT_RAYTRACE_BATCH`: trace rays in batches of 10,000.

These options are intended to preserve the calculation result while reducing memory consumption.

## Data and reproducibility

- Patient data source: [PortPy-Project/PortPy_Dataset](https://huggingface.co/datasets/PortPy-Project/PortPy_Dataset).
- Patient data, DICOM files, influence matrices and generated results are excluded by `.gitignore`.
- Beamlet weights, CT grid and calibration rule are shared across engines to make the comparisons consistent.
- The OpenTPS beam model (`model_tuned.json`, included) and the pencil-beam attenuation (0.0049 mm⁻¹, in [compare_dose_matrices.py](scripts/compare_dose_matrices.py)) were tuned to reference open-field data. Calibration factors are fitted separately for every engine and patient.
