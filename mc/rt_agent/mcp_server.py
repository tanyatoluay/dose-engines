"""MCP server exposing the planning environment to the Claude desktop app
(or any MCP client, e.g. Claude Code).

Same six tools as the experiment agent, plus two demo-only helpers
(reset_session, get_session_summary). Budget, validation and logging are
enforced here, so the app gets the same guardrails as the experiments.

Run directly for a quick check:   python -m rt_agent.mcp_server
Config via environment variables:
  RT_AGENT_CONFIG   path to experiment JSON (default config/experiment.json)
  RT_AGENT_PATIENT  patient id (default: first patient in the config)
  RT_AGENT_LOG_DIR  where to write logs (default results/mcp_sessions/<timestamp>)

IMPORTANT: stdio transport -> never print() to stdout in this process.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from pathlib import Path

try:  # MCP Python SDK 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # MCP Python SDK 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from .config import PROJECT_ROOT, build_backend, build_env, load_config
from .tools import DESCRIPTIONS

logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="[rt-planner] %(message)s")
log = logging.getLogger("rt-planner")

INSTRUCTIONS = (
    "Research-only radiotherapy planning environment (PortPy lung IMRT). You can tune the weights of "
    "inverse-planning objectives and re-optimize, within a fixed optimizer budget. Plans are scored by "
    "a fixed scorecard (0-100). Start with get_objective_weights and evaluate_plan. To plan on your own "
    "DICOM data (CT, RTSTRUCT, RTPLAN), call load_dicom_patient first; render_dose_figures then draws dose "
    "heatmaps and DVHs. Not for clinical use."
)

server = _Server("rt-planner", instructions=INSTRUCTIONS)

_lock = threading.Lock()
_state: dict = {}


def _env():
    """Lazily build the environment on first use (PortPy loading can be slow)."""
    with _lock:
        if "env" not in _state:
            cfg = load_config(os.environ.get("RT_AGENT_CONFIG", "config/experiment.json"))
            patient = os.environ.get("RT_AGENT_PATIENT", cfg["patients"][0])
            out = os.environ.get("RT_AGENT_LOG_DIR") or \
                PROJECT_ROOT / "results" / "mcp_sessions" / time.strftime("%Y%m%d-%H%M%S")
            log.info("loading backend=%s patient=%s", cfg["backend"], patient)
            backend = build_backend(cfg, patient)
            _state.update(cfg=cfg, patient=patient, backend=backend, out=Path(out))
            _state["env"] = build_env(cfg, backend, out_dir=out)
            log.info("ready; logs in %s", out)
        return _state["env"]


def _call(name: str, **args) -> dict:
    args = {k: v for k, v in args.items() if v is not None}
    return _env().dispatch(name, args, caller="mcp")


@server.tool(description=DESCRIPTIONS["get_plan_metrics"])
def get_plan_metrics(iteration: int | None = None) -> dict:
    return _call("get_plan_metrics", iteration=iteration)


@server.tool(description=DESCRIPTIONS["get_objective_weights"])
def get_objective_weights() -> dict:
    return _call("get_objective_weights")


@server.tool(description=DESCRIPTIONS["adjust_weight"])
def adjust_weight(objective_id: str, factor: float) -> dict:
    return _call("adjust_weight", objective_id=objective_id, factor=factor)


@server.tool(description=DESCRIPTIONS["run_optimizer"])
def run_optimizer() -> dict:
    return _call("run_optimizer")


@server.tool(description=DESCRIPTIONS["evaluate_plan"])
def evaluate_plan(iteration: int | None = None) -> dict:
    return _call("evaluate_plan", iteration=iteration)


@server.tool(description=DESCRIPTIONS["compare_iterations"])
def compare_iterations(iteration_a: int, iteration_b: int) -> dict:
    return _call("compare_iterations", iteration_a=iteration_a, iteration_b=iteration_b)


@server.tool(description="Demo helper: summary of this session (initial vs best score, score trajectory, "
                         "best weights, optimizer calls used).")
def get_session_summary() -> dict:
    env = _env()
    return {"patient": _state["patient"], **env.summary()}


@server.tool(description="Demo helper: discard all iterations and restart from the fixed-weight plan "
                         "with a fresh optimizer budget.")
def reset_session() -> dict:
    env = _env()
    env.reset()
    return {"status": "reset", "optimizer_calls_remaining": env.remaining_budget,
            "score": env.iterations[0]["evaluation"]["score"]}


@server.tool(description="Load a patient from a DICOM folder (CT + RTSTRUCT, optionally RTPLAN; subfolders are "
                         "searched). Computes the dose influence matrix with the open-source pyRadPlan pencil-beam "
                         "engine (about 30 s for a lung case, cached afterwards), then optimizes the plan with the "
                         "protocol's default weights as iteration 0. Replaces the current session. Beams and "
                         "prescription come from the RTPLAN.")
def load_dicom_patient(dicom_dir: str, patient_id: str | None = None) -> dict:
    from .backends.dicom_backend import DicomBackend
    from .config import build_env
    p = Path(dicom_dir).expanduser().resolve()
    if not p.exists():
        return {"error": f"folder not found: {p}"}
    cfg = load_config(os.environ.get("RT_AGENT_DICOM_CONFIG", "config/dicom_lung.json"))
    pid = patient_id or Path(dicom_dir).expanduser().name  # keep a symlink's name
    with _lock:
        backend = DicomBackend(pid, dicom_dir=str(p), progress=log.info,
                               **{k: v for k, v in cfg["dicom"].items() if k not in ("dicom_root", "dicom_dir")})
        out = PROJECT_ROOT / "results" / "mcp_sessions" / f"{time.strftime('%Y%m%d-%H%M%S')}_{pid}"
        _state.update(cfg=cfg, patient=pid, backend=backend, out=out)
        _state["env"] = build_env(cfg, backend, out_dir=out)
    env = _state["env"]
    d = backend.describe()
    return {"patient": pid, "prescription": d["prescription"], "beams_gantry_deg": d["beams_gantry_deg"],
            "structures_found": d["structure_map"], "dose_matrix_shape": d["influence_matrix_shape"],
            "engine": d["engine"], "notes": d["notes"],
            "iteration0_score": env.iterations[0]["evaluation"]["score"],
            "optimizer_calls_remaining": env.remaining_budget}


@server.tool(description="Render the dose distribution of a plan as PNG heatmaps (axial/coronal/sagittal through "
                         "the target and an axial montage, dose wash over CT with contours and the 95% isodose), "
                         "its DVH and the fluence maps. Omit `iteration` for the best plan so far. Only for "
                         "patients loaded from DICOM. Returns the file paths.")
def render_dose_figures(iteration: int | None = None) -> dict:
    env = _env()
    backend = _state["backend"]
    if not hasattr(backend, "dose_cube"):
        return {"error": "dose figures need the DICOM backend; call load_dicom_patient first"}
    it = env.best_iteration() if iteration is None else env._resolve_iteration(iteration)
    from .visualize import save_plan_figures
    out = Path(_state["out"]) / f"figures_iter{it['iteration']}"
    compare = ("iteration 0", env._handles[0]) if it["iteration"] else None
    paths = save_plan_figures(backend, env._handles[it["iteration"]], out, compare=compare)
    return {"iteration": it["iteration"], "score": it["evaluation"]["score"], "files": paths}


def main() -> None:
    server.run()  # stdio transport


if __name__ == "__main__":
    main()
