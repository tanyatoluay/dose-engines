"""One command from DICOM to an optimized plan with figures.

    python scripts/plan_from_dicom.py path/to/dicom_folder --method rule --out results/my_patient

  1. scans the folder (subfolders too) for CT, RTSTRUCT and RTPLAN
  2. computes the dose influence matrix with pyRadPlan (cached as H5, first run only)
  3. optimizes beamlet intensities; --method chooses who tunes the objective weights:
       fixed  - protocol default weights only (1 solve)
       rule   - rule-based tuning within the budget
       random - random tuning
       llm    - the Claude agent (needs ANTHROPIC_API_KEY; --mock for an offline test)
  4. writes the scorecard, dose heatmaps (axial/coronal/sagittal + axial montage),
     DVH, fluence maps and the 3D dose (H5) of the best plan

Research use only. The dose engine is a generic pencil-beam model, not your TPS.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rt_agent.baselines import BASELINES  # noqa: E402
from rt_agent.config import build_env, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dicom_dir")
    ap.add_argument("--config", default="config/dicom_lung.json")
    ap.add_argument("--patient-id", default=None, help="name for outputs/cache (default: folder name)")
    ap.add_argument("--method", default="rule", choices=["fixed", "rule", "random", "llm"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--budget", type=int, default=None, help="optimizer calls (default from config)")
    ap.add_argument("--recompute-dose", action="store_true", help="ignore the cached dose matrix")
    ap.add_argument("--cmap", default="inferno", help="dose colormap, e.g. inferno or jet")
    ap.add_argument("--mock", action="store_true", help="offline mock client for --method llm")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if cfg["backend"] != "dicom":
        sys.exit("this script needs a config with backend 'dicom' (e.g. config/dicom_lung.json)")
    if a.budget is not None:
        cfg["budget"] = a.budget
    pid = a.patient_id or Path(a.dicom_dir).name   # before resolve(): keep a symlink's name
    dicom_dir = Path(a.dicom_dir).resolve()
    out = Path(a.out or ROOT / "results" / f"dicom_{pid}_{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)

    from rt_agent.backends.dicom_backend import DicomBackend
    t0 = time.perf_counter()
    backend = DicomBackend(pid, dicom_dir=str(dicom_dir), force_recompute=a.recompute_dose,
                           progress=lambda m: print(m, flush=True),
                           **{k: v for k, v in cfg["dicom"].items() if k not in ("dicom_root", "dicom_dir")})
    d = backend.describe()
    print(f"\npatient {pid}: {d['prescription']}, {len(d['beams_gantry_deg'])} beams "
          f"{d['beams_gantry_deg']}, dij {d['influence_matrix_shape']} ({time.perf_counter() - t0:.0f} s)")
    print("structures:", d["structure_map"])
    for n in d["notes"]:
        print("note:", n)

    env = build_env(cfg, backend, out_dir=out)
    it0 = env.iterations[0]
    print(f"\niteration 0 (protocol weights): score {it0['evaluation']['score']:.2f}, "
          f"{it0['evaluation']['n_passed']}/{it0['evaluation']['n_criteria']} criteria, "
          f"{it0['solve_time_s']:.0f} s")
    if a.method in BASELINES:
        rng = np.random.default_rng(cfg.get("seed", 0))
        info = BASELINES[a.method](env, rng=rng)
    else:
        from rt_agent.agent import ClaudeAgent
        if a.mock:
            sys.path.insert(0, str(ROOT / "tests"))
            from mock_client import MockClaudeClient
            client = MockClaudeClient()
        else:
            import anthropic
            client = anthropic.Anthropic(max_retries=6)
        llm = cfg["llm"]
        info = ClaudeAgent(client, llm["model"], max_tokens=llm.get("max_tokens", 2048),
                           temperature=llm.get("temperature"), max_api_calls=llm.get("max_api_calls", 80)).run(env)

    best = env.best_iteration()
    result = env._handles[best["iteration"]]
    from rt_agent.visualize import plot_dose_views, save_dose_h5, save_plan_figures

    # Reference: the RTDOSE shipped with the RTPLAN (for PortPy data: the ECHO benchmark
    # plan, dose computed in Eclipse), scored with the same scorecard on the same grid.
    ref = backend.reference_result()
    ref_eval = None
    if ref is not None:
        ref_metrics = {}
        for name, kind, struct, param in env._obs_metrics:
            try:
                ref_metrics[name] = backend.metric(ref, kind, struct, param)
            except Exception:
                ref_metrics[name] = float("nan")
        ref_eval = env.scorecard.evaluate(ref_metrics)
        compare = ("reference RTDOSE", ref)
        plot_dose_views(backend, ref, out / "reference_dose_views.png", cmap=a.cmap,
                        title=f"{pid}: reference dose from the RTDOSE file (TPS)")
    else:
        compare = ("iteration 0", env._handles[0]) if best["iteration"] else None
    figs = save_plan_figures(backend, result, out, cmap=a.cmap, compare=compare)
    if ref is not None:
        figs["reference_dose_views"] = str(out / "reference_dose_views.png")
    save_dose_h5(backend, result, out / "dose_best_plan.h5")
    not_eval = getattr(env.scorecard, "not_evaluable", [])
    summary = {"patient": pid, "dicom_dir": str(dicom_dir), "method": a.method, **env.summary(), **info,
               "criteria_not_evaluable": not_eval, "reference_evaluation": ref_eval,
               "figures": figs, "backend": d}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print(f"\nbest plan: iteration {best['iteration']}, score {best['evaluation']['score']:.2f}, "
          f"{best['evaluation']['n_passed']}/{best['evaluation']['n_criteria']} criteria"
          + (f"   |   reference RTDOSE: score {ref_eval['score']:.2f}, "
             f"{ref_eval['n_passed']}/{ref_eval['n_criteria']}" if ref_eval else ""))
    refrows = {c["criterion"]: c for c in ref_eval["criteria"]} if ref_eval else {}
    print(f"  {'criterion':16s} {'this plan':>9s}  {'reference':>9s}  requirement")
    for c in best["evaluation"]["criteria"]:
        fmt = lambda r: "n/a" if r is None or r.get("value") is None else \
            f"{r['value']:.2f}{'' if r['passed'] else '!'}"
        print(f"  {c['criterion']:16s} {fmt(c):>9s}  {fmt(refrows.get(c['criterion'])):>9s}  {c['requirement']}")
    if not_eval:
        print(f"  not evaluable (structure not contoured): {', '.join(not_eval)}")
    print("  (! = fails the limit)")
    print(f"\nfigures and summary in {out}")


if __name__ == "__main__":
    main()
