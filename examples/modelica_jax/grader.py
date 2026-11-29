"""Multiplicative zero-multiplier grader for Modelica-to-JAX benchmark tasks.

Orchestrates OpenModelica (`omc`) reference generation (full multi-point trajectories
plus central finite-difference parameter sensitivities) and invokes `eval_worker.py`
in an isolated subprocess (or through a sandboxed GPU `ShellRunner`).

Security / isolation invariant:
  - `payload.json` passed to the candidate subprocess contains ONLY public inputs
    (`y0_default`, `test_cases`, `t_grid`, `probe_indices`, `bounds_lo`, `bounds_hi`).
  - Zero reference (`gold`) values, trajectory targets, or `omc` sensitivities are
    ever written to `payload.json` or visible to the candidate worker.
  - All Gate 1–5 checks (trajectory L2/Linf parity, molar conservation, adjoint/FD/omc
    sensitivity verification, and scoring) execute strictly in this trusted parent process.
"""

from __future__ import annotations

import ast
import asyncio
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from meshswarm import RunResult  # noqa: E402
from meshswarm.shell import ShellRunner  # noqa: E402
from meshevolve import Grade  # noqa: E402
from tasks import DELIVERABLE, HERE, STAGE_HOLDUPS_16, TASKS, THRESHOLDS_S, BenchmarkTask  # noqa: E402

EVAL_WORKER_PY = HERE / "eval_worker.py"
N_TRAJ_POINTS = 51  # Evenly spaced sample points across [0, t_end] (inclusive)
DEFAULT_PROBE_COUNT = 2
OMC_FD_REL_STEP = 1.0e-3
OMC_GRAD_RTOL = 2.5e-2

_BANNED_MODULES = {"subprocess", "pty", "ctypes", "cffi", "socket"}
_BANNED_ATTRS = {"system", "popen", "posix_spawn", "posix_spawnp", "stop_gradient", "execv", "execve", "execvp"}


def forbidden_construct(code: str) -> str | None:
    """AST-based static check: blocks banned imports/calls/literals while ignoring comments & docstrings."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"syntax error at line {exc.lineno}: {exc.msg}"

    # Collect docstring Constant nodes so prose comments like "matches omc reference" are never penalized.
    doc_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                doc_nodes.add(id(first.value))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in _BANNED_MODULES:
                    return alias.name
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top in _BANNED_MODULES:
                return node.module or top
            for alias in node.names:
                if alias.name in _BANNED_ATTRS or alias.name in _BANNED_MODULES:
                    return alias.name
        elif isinstance(node, ast.Attribute) and node.attr in _BANNED_ATTRS:
            return node.attr
        elif isinstance(node, ast.Name) and node.id == "stop_gradient":
            return node.id
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "update"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "jax_enable_x64"
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value is False
            ):
                return "jax_enable_x64=False"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_nodes:
            val = node.value
            if ".mesh" in val:
                return ".mesh"
            if val.strip() == "omc" or val.strip().startswith("omc "):
                return "omc"
    return None


def score_of(combined_seconds: float) -> float:
    return round(10.0 * sum(1 for r in THRESHOLDS_S if combined_seconds <= r) / len(THRESHOLDS_S), 2)


def make_t_grid(t_end: float, n_points: int = N_TRAJ_POINTS) -> list[float]:
    if n_points < 2:
        return [float(t_end)]
    return [float(t_end) * k / (n_points - 1) for k in range(n_points)]


def sample_csv_trajectory(csv_path: Path, obs_names: list[str], t_grid: list[float]) -> list[list[float]]:
    """Interpolate OpenModelica CSV output onto `t_grid`, keeping post-event values at duplicate timestamps."""
    times: list[float] = []
    values: list[list[float]] = []
    with open(csv_path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            t_val = float(row["time"])
            obs_row = [float(row[col]) for col in obs_names]
            if times and abs(t_val - times[-1]) <= 1.0e-12:
                times[-1] = t_val
                values[-1] = obs_row
            else:
                times.append(t_val)
                values.append(obs_row)
    if not times:
        raise RuntimeError(f"Empty OpenModelica CSV: {csv_path}")

    sampled: list[list[float]] = []
    n_rows = len(times)
    idx = 0
    for tg in t_grid:
        if tg <= times[0]:
            sampled.append(list(values[0]))
            continue
        if tg >= times[-1]:
            sampled.append(list(values[-1]))
            continue
        while idx + 1 < n_rows and times[idx + 1] < tg:
            idx += 1
        t0, t1 = times[idx], times[idx + 1]
        if t1 <= t0 + 1.0e-15:
            sampled.append(list(values[idx + 1]))
        else:
            alpha = (tg - t0) / (t1 - t0)
            v0, v1 = values[idx], values[idx + 1]
            sampled.append([a + alpha * (b - a) for a, b in zip(v0, v1)])
    return sampled


def _omc_prefix(workdir: Path) -> list[str]:
    sif = os.environ.get("OMC_SIF")
    repos = os.environ.get("MODELICA_REPOS")
    omlib = os.environ.get("OPENMODELICALIBRARY", "")
    if sif and Path(sif).is_file():
        cmd = [
            "apptainer", "exec", "--containall", "--no-home",
            "--pwd", str(workdir),
            "--bind", f"{workdir}:{workdir}",
        ]
        if repos and Path(repos).is_dir():
            cmd += ["--bind", f"{repos}:{repos}:ro"]
        if omlib:
            cmd += ["--env", f"OPENMODELICALIBRARY={omlib}"]
        cmd += [sif]
        return cmd
    if shutil.which("omc"):
        return []
    raise RuntimeError("OpenModelica (`OMC_SIF` or `omc`) is not configured in this environment")


def _run_omc_case(
    prefix: list[str],
    work: Path,
    model_name: str,
    param_names: list[str],
    p_vals: list[float],
    csv_name: str,
) -> Path:
    override = ",".join(f"{k}={v:.12g}" for k, v in zip(param_names, p_vals))
    r = subprocess.run(
        prefix + [f"./{model_name}", f"-override={override}", f"-r={csv_name}"],
        cwd=work, capture_output=True, text=True, timeout=120,
    )
    csv_path = work / csv_name
    if r.returncode != 0 or not csv_path.is_file():
        raise RuntimeError(f"OpenModelica run ({override}) failed:\n{r.stdout}\n{r.stderr}")
    return csv_path


def compute_omc_gold(
    task: BenchmarkTask,
    scratch_root: Path | None = None,
    *,
    n_traj_points: int = N_TRAJ_POINTS,
    probe_count: int = DEFAULT_PROBE_COUNT,
) -> dict[str, Any]:
    """Compile `task.model_path` once with OpenModelica and compute:
      - `t_grid`: evenly spaced trajectory sample times in `[0, task.t_end]`
      - `final`: `(n_test, n_obs)` observables at `t_end`
      - `trajectories`: `(n_test, n_traj_points, n_obs)` full trajectories
      - `probe_indices`: indices of held-out cases probed for direct `omc` FD sensitivities
      - `omc_fd_jac`: `(n_probes, n_obs, n_params)` central finite-difference Jacobians from `omc`
    """
    work = Path(tempfile.mkdtemp(prefix=f"omc-gold-{task.name}-", dir=scratch_root))
    t_grid = make_t_grid(task.t_end, n_traj_points)
    try:
        shutil.copyfile(task.model_path, work / task.model_file)
        prefix = _omc_prefix(work)
        omlib = os.environ.get("OPENMODELICALIBRARY", "")
        tf_lib = os.environ.get("TRANSFORM_LIB", "")

        setup_lines = []
        if omlib:
            setup_lines.append(f'setModelicaPath("{omlib}");')
        if task.needs_transform:
            setup_lines.append("if not loadModel(Modelica) then print(getErrorString()); exit(1); end if;")
            if tf_lib:
                setup_lines.append(f'if not loadFile("{tf_lib}") then print(getErrorString()); exit(1); end if;')
        setup_lines += [
            f'if not loadFile("{task.model_file}") then print(getErrorString()); exit(1); end if;',
            f'res := buildModel({task.model_name}, startTime=0.0, stopTime={task.t_end}, '
            f'numberOfIntervals=500, tolerance=1e-10, method="dassl", outputFormat="csv");',
            'if res[1] == "" then print(getErrorString()); exit(1); end if;',
        ]
        (work / "build_gold.mos").write_text("\n".join(setup_lines) + "\n", encoding="utf-8")
        b = subprocess.run(prefix + ["omc", "build_gold.mos"], cwd=work, capture_output=True, text=True, timeout=300)
        if b.returncode != 0 or not (work / task.model_name).is_file():
            raise RuntimeError(f"OpenModelica buildModel failed for {task.model_name}:\n{b.stdout}\n{b.stderr}")

        final_rows: list[list[float]] = []
        traj_rows: list[list[list[float]]] = []
        for idx, p_vals in enumerate(task.test_cases):
            csv_path = _run_omc_case(prefix, work, task.model_name, task.param_names, p_vals, f"case_{idx}.csv")
            traj = sample_csv_trajectory(csv_path, task.obs_names, t_grid)
            traj_rows.append(traj)
            final_rows.append(list(traj[-1]))

        # Direct OpenModelica central finite-difference sensitivities on probe cases
        probe_indices = list(range(min(probe_count, len(task.test_cases))))
        omc_fd_jac: list[list[list[float]]] = []
        n_obs = len(task.obs_names)
        n_params = len(task.param_names)
        for ci in probe_indices:
            p_base = list(task.test_cases[ci])
            jac_k = [[0.0] * n_params for _ in range(n_obs)]
            for j in range(n_params):
                h = OMC_FD_REL_STEP * max(abs(p_base[j]), 0.1)
                p_plus = list(p_base)
                p_minus = list(p_base)
                p_plus[j] += h
                p_minus[j] -= h
                csv_p = _run_omc_case(prefix, work, task.model_name, task.param_names, p_plus, f"fd_{ci}_{j}_p.csv")
                csv_m = _run_omc_case(prefix, work, task.model_name, task.param_names, p_minus, f"fd_{ci}_{j}_m.csv")
                obs_p = sample_csv_trajectory(csv_p, task.obs_names, [task.t_end])[-1]
                obs_m = sample_csv_trajectory(csv_m, task.obs_names, [task.t_end])[-1]
                for o in range(n_obs):
                    jac_k[o][j] = (obs_p[o] - obs_m[o]) / (2.0 * h)
            omc_fd_jac.append(jac_k)

        return {
            "t_grid": t_grid,
            "final": final_rows,
            "trajectories": traj_rows,
            "probe_indices": probe_indices,
            "omc_fd_jac": omc_fd_jac,
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _normalize_gold(gold_override: list[list[float]] | dict[str, Any], task: BenchmarkTask) -> dict[str, Any]:
    """Accept either legacy 2D final-state list or structured `compute_omc_gold` dict."""
    if isinstance(gold_override, dict):
        final_rows = [list(map(float, row)) for row in gold_override["final"]]
        t_grid = [float(t) for t in gold_override.get("t_grid", make_t_grid(task.t_end))]
        trajectories = gold_override.get("trajectories")
        if trajectories is not None:
            trajectories = [[[float(v) for v in row] for row in case] for case in trajectories]
        probe_indices = [int(i) for i in gold_override.get("probe_indices", list(range(min(DEFAULT_PROBE_COUNT, len(final_rows)))))]
        omc_fd_jac = gold_override.get("omc_fd_jac")
        if omc_fd_jac is not None:
            omc_fd_jac = [[[float(v) for v in row] for row in mat] for mat in omc_fd_jac]
        return {
            "t_grid": t_grid,
            "final": final_rows,
            "trajectories": trajectories,
            "probe_indices": probe_indices,
            "omc_fd_jac": omc_fd_jac,
        }
    final_rows = [list(map(float, row)) for row in gold_override]
    return {
        "t_grid": make_t_grid(task.t_end),
        "final": final_rows,
        "trajectories": None,
        "probe_indices": list(range(min(DEFAULT_PROBE_COUNT, len(final_rows)))),
        "omc_fd_jac": None,
    }


def _all_finite(obj: Any) -> bool:
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, list):
        return all(_all_finite(x) for x in obj)
    return False


def _shape_2d(mat: Any, rows: int, cols: int) -> bool:
    return isinstance(mat, list) and len(mat) == rows and all(isinstance(r, list) and len(r) == cols for r in mat)


def _shape_3d(arr: Any, d0: int, d1: int, d2: int) -> bool:
    return (
        isinstance(arr, list)
        and len(arr) == d0
        and all(_shape_2d(sub, d1, d2) for sub in arr)
    )


def evaluate_worker_report(
    report: dict[str, Any],
    task: BenchmarkTask,
    gold: dict[str, Any],
    *,
    n_ensemble: int,
    require_full_trajectory: bool = False,
) -> Grade:
    """Trusted parent-process evaluation of raw outputs returned by `eval_worker.py`."""
    if not report.get("ok"):
        return Grade(0.0, f"[{report.get('stage')}] {report.get('reason')}")

    gold_final: list[list[float]] = gold["final"]
    n_test = len(gold_final)
    n_obs = len(task.obs_names)
    n_params = len(task.param_names)

    # Gate 1: Shape, dtype & finiteness
    obs_got = report.get("obs_test")
    if not _shape_2d(obs_got, n_test, n_obs) or not _all_finite(obs_got):
        return Grade(0.0, "[compile] forward_ensemble returned invalid shape or non-finite values")

    # Gate 2a: Held-out final-state parity against OpenModelica
    max_traj_err = 0.0
    worst_ci, worst_oi = 0, 0
    for ci in range(n_test):
        for oi in range(n_obs):
            denom = max(abs(gold_final[ci][oi]), task.traj_atol)
            err = abs(obs_got[ci][oi] - gold_final[ci][oi]) / denom
            if err > max_traj_err:
                max_traj_err = err
                worst_ci, worst_oi = ci, oi

    if max_traj_err > task.traj_rtol:
        return Grade(
            0.0,
            f"[traj_gold] held-out case {worst_ci} `{task.obs_names[worst_oi]}` got "
            f"{obs_got[worst_ci][worst_oi]:.6g} vs OpenModelica {gold_final[worst_ci][worst_oi]:.6g} "
            f"(rel err {max_traj_err:.3e} > {task.traj_rtol:.1e})",
        )

    # Gate 2b: Full-trajectory L2 and Linf parity across [0, t_end]
    gold_trajs = gold.get("trajectories")
    obs_traj = report.get("obs_traj")
    traj_l2_err: float | None = None
    traj_linf_err: float | None = None
    if require_full_trajectory and obs_traj is None:
        return Grade(0.0, "[traj_gold] candidate missing `forward_trajectory` required for full-trajectory check")
    if obs_traj is not None and gold_trajs is not None:
        n_times = len(gold["t_grid"])
        if not _shape_3d(obs_traj, n_test, n_times, n_obs) or not _all_finite(obs_traj):
            return Grade(0.0, f"[traj_gold] forward_trajectory returned invalid shape (expected {(n_test, n_times, n_obs)}) or NaN/Inf")
        sq_sum = 0.0
        count = 0
        linf = 0.0
        w_ci, w_ti, w_oi = 0, 0, 0
        for ci in range(n_test):
            for ti in range(n_times):
                for oi in range(n_obs):
                    denom = max(abs(gold_trajs[ci][ti][oi]), task.traj_atol)
                    rel = abs(obs_traj[ci][ti][oi] - gold_trajs[ci][ti][oi]) / denom
                    sq_sum += rel * rel
                    count += 1
                    if rel > linf:
                        linf = rel
                        w_ci, w_ti, w_oi = ci, ti, oi
        traj_l2_err = math.sqrt(sq_sum / max(count, 1))
        traj_linf_err = linf
        max_traj_err = max(max_traj_err, traj_linf_err)
        if traj_l2_err > task.traj_rtol:
            return Grade(
                0.0,
                f"[traj_gold] full-trajectory L2 rel error {traj_l2_err:.3e} > {task.traj_rtol:.1e}",
            )
        if traj_linf_err > 2.0 * task.traj_rtol:
            return Grade(
                0.0,
                f"[traj_gold] full-trajectory Linf rel error {traj_linf_err:.3e} > {2.0 * task.traj_rtol:.1e} "
                f"(case {w_ci} t={gold['t_grid'][w_ti]:.3g}s `{task.obs_names[w_oi]}`)",
            )

    # Gate 3: 1,000-trajectory molar conservation (checked strictly in trusted parent)
    obs_ens_tail3 = report.get("obs_ens_tail3")
    if not _shape_2d(obs_ens_tail3, n_ensemble, 3) or not _all_finite(obs_ens_tail3):
        return Grade(0.0, "[conservation] 1,000-ensemble returned invalid shape or NaN/Inf")

    if task.conservation_kind == "sum_last3":
        init_tot = float(sum(task.y0_default[-3:]))
        cons_err = max(abs(sum(row) - init_tot) / init_tot for row in obs_ens_tail3)
    elif task.conservation_kind == "hdt_column16":
        xh2_0 = task.y0_default[:16]
        xhd_0 = task.y0_default[16:]
        xt2_0 = [1.0 - a - b for a, b in zip(xh2_0, xhd_0)]
        want_tots = [
            sum(m * x for m, x in zip(STAGE_HOLDUPS_16, xh2_0)),
            sum(m * x for m, x in zip(STAGE_HOLDUPS_16, xhd_0)),
            sum(m * x for m, x in zip(STAGE_HOLDUPS_16, xt2_0)),
        ]
        cons_err = max(
            abs(row[k] - want_tots[k]) / want_tots[k]
            for row in obs_ens_tail3
            for k in range(3)
        )
    else:
        return Grade(0.0, f"[conservation] unknown conservation_kind {task.conservation_kind}")

    if cons_err >= 1.0e-11:
        return Grade(
            0.0,
            f"[conservation] molar conservation drift {cons_err:.3e} >= 1e-11 across {n_ensemble} trajectories",
        )

    # Gate 4: Adjoint / reverse-mode sensitivity checks (all evaluated in trusted parent)
    obs_cl = report.get("obs_cl")
    ad_grad = report.get("ad_grad")
    jvp_grad = report.get("jvp_grad")
    cl_fd = report.get("cl_fd")
    fresh_fd = report.get("fresh_fd")
    if (
        not _shape_2d(obs_cl, n_test, n_obs) or not _all_finite(obs_cl)
        or not _shape_2d(ad_grad, n_test, n_params) or not _all_finite(ad_grad)
        or not _shape_2d(jvp_grad, n_test, n_params) or not _all_finite(jvp_grad)
        or not _shape_2d(cl_fd, n_test, n_params) or not _all_finite(cl_fd)
        or not _shape_2d(fresh_fd, n_test, n_params) or not _all_finite(fresh_fd)
    ):
        return Grade(0.0, "[adjoint] missing, misshapen, or non-finite sensitivity arrays")

    cl_consistency = max(
        abs(obs_cl[ci][oi] - obs_got[ci][oi]) / max(abs(gold_final[ci][oi]), task.traj_atol)
        for ci in range(n_test)
        for oi in range(n_obs)
    )
    if cl_consistency > 1.0e-5:
        return Grade(
            0.0,
            f"[adjoint] differentiable_closure output differs from forward_ensemble (rel diff {cl_consistency:.3e})",
        )

    col_max = [max(abs(fresh_fd[ci][j]) for ci in range(n_test)) for j in range(n_params)]
    grad_floor = [max(m * 5.0e-3, 1.0e-5) for m in col_max]

    rel_jvp_err = max(
        abs(ad_grad[ci][j] - jvp_grad[ci][j]) / max(abs(jvp_grad[ci][j]), grad_floor[j])
        for ci in range(n_test)
        for j in range(n_params)
    )
    rel_cl_err = max(
        abs(ad_grad[ci][j] - cl_fd[ci][j]) / max(abs(cl_fd[ci][j]), grad_floor[j])
        for ci in range(n_test)
        for j in range(n_params)
    )
    rel_fresh_err = 0.0
    wf_i, wf_j = 0, 0
    for ci in range(n_test):
        for j in range(n_params):
            err = abs(ad_grad[ci][j] - fresh_fd[ci][j]) / max(abs(fresh_fd[ci][j]), grad_floor[j])
            if err > rel_fresh_err:
                rel_fresh_err = err
                wf_i, wf_j = ci, j

    if rel_jvp_err >= 1.0e-10:
        return Grade(0.0, f"[adjoint] reverse-mode VJP vs forward-mode JVP rel error {rel_jvp_err:.3e} >= 1e-10")
    if rel_cl_err >= 5.0e-5:
        return Grade(0.0, f"[adjoint] reverse-mode grad vs closure FD rel error {rel_cl_err:.3e} >= 5e-5")
    if rel_fresh_err >= 1.5e-2:
        return Grade(
            0.0,
            f"[adjoint] reverse-mode grad vs fresh forward FD rel error {rel_fresh_err:.3e} >= 1.5e-2 "
            f"(case {wf_i} param `{task.param_names[wf_j]}`: AD={ad_grad[wf_i][wf_j]:.5g}, FD={fresh_fd[wf_i][wf_j]:.5g})",
        )

    # Gate 4b: Direct OpenModelica finite-difference sensitivity check on probe cases
    omc_fd_jac = gold.get("omc_fd_jac")
    probe_indices: list[int] = gold.get("probe_indices") or []
    ad_probe_jac = report.get("ad_probe_jac")
    rel_omc_grad_err: float | None = None
    if omc_fd_jac is not None and probe_indices:
        n_probes = len(probe_indices)
        if not _shape_3d(ad_probe_jac, n_probes, n_obs, n_params) or not _all_finite(ad_probe_jac):
            return Grade(0.0, "[adjoint] missing or non-finite probe Jacobian `ad_probe_jac` for OpenModelica sensitivity check")
        worst_omc = 0.0
        wo_k, wo_o, wo_j = 0, 0, 0
        for k, ci in enumerate(probe_indices):
            s_omc = [
                [
                    omc_fd_jac[k][o][j] * max(abs(task.test_cases[ci][j]), 0.1) / max(abs(gold_final[ci][o]), task.traj_atol)
                    for j in range(n_params)
                ]
                for o in range(n_obs)
            ]
            s_ad = [
                [
                    ad_probe_jac[k][o][j] * max(abs(task.test_cases[ci][j]), 0.1) / max(abs(gold_final[ci][o]), task.traj_atol)
                    for j in range(n_params)
                ]
                for o in range(n_obs)
            ]
            max_sens = max(abs(s_omc[o][j]) for o in range(n_obs) for j in range(n_params))
            floor_s = max(5.0e-3 * max_sens, 1.0e-4)
            for o in range(n_obs):
                for j in range(n_params):
                    err = abs(s_ad[o][j] - s_omc[o][j]) / max(abs(s_omc[o][j]), floor_s)
                    if err > worst_omc:
                        worst_omc = err
                        wo_k, wo_o, wo_j = k, o, j
        rel_omc_grad_err = worst_omc
        if rel_omc_grad_err >= OMC_GRAD_RTOL:
            ci = probe_indices[wo_k]
            return Grade(
                0.0,
                f"[adjoint_omc] candidate jax.grad disagrees with OpenModelica FD sensitivity "
                f"(rel err {rel_omc_grad_err:.3e} >= {OMC_GRAD_RTOL:.1e}; case {ci} "
                f"d`{task.obs_names[wo_o]}`/d`{task.param_names[wo_j]}`: "
                f"AD={ad_probe_jac[wo_k][wo_o][wo_j]:.5g}, OMC={omc_fd_jac[wo_k][wo_o][wo_j]:.5g})",
            )

    # Gate 5: Timing & score ladder
    t_fwd_med = float(report.get("t_fwd_med", -1.0))
    t_grad_med = float(report.get("t_grad_med", -1.0))
    if not (math.isfinite(t_fwd_med) and math.isfinite(t_grad_med) and t_fwd_med >= 0.0 and t_grad_med >= 0.0):
        return Grade(0.0, "[timing] invalid timing measurements from eval_worker")

    t_comb = t_fwd_med + t_grad_med
    sc = score_of(t_comb)
    extra = []
    if traj_l2_err is not None and traj_linf_err is not None:
        extra.append(f"traj_l2/linf={traj_l2_err:.2e}/{traj_linf_err:.2e}")
    if rel_omc_grad_err is not None:
        extra.append(f"omc_grad={rel_omc_grad_err:.2e}")
    extra_s = (", " + ", ".join(extra)) if extra else ""
    return Grade(
        sc,
        f"passed all 4 gates on {report.get('device', 'unknown')} | "
        f"1k-fwd={t_fwd_med:.4f}s + 64-grad={t_grad_med:.4f}s "
        f"(total {t_comb:.4f}s) | omc_err={max_traj_err:.2e}, "
        f"mass_err={cons_err:.2e}, adj_err={rel_cl_err:.2e}/{rel_fresh_err:.2e}{extra_s}",
    )


def build_worker_payload(
    cand: Path,
    result_json: Path,
    task: BenchmarkTask,
    gold: dict[str, Any],
    *,
    n_ensemble: int,
    repeats: int,
) -> dict[str, Any]:
    """Construct the sanitized payload passed to `eval_worker.py` (contains ZERO gold reference data)."""
    return {
        "candidate": str(cand),
        "result_path": str(result_json),
        "y0_default": list(task.y0_default),
        "test_cases": task.test_cases,
        "t_grid": list(gold["t_grid"]),
        "probe_indices": list(gold["probe_indices"]),
        "n_obs": len(task.obs_names),
        "n_ensemble": n_ensemble,
        "repeats": repeats,
        "bounds_lo": task.ensemble_bounds[0],
        "bounds_hi": task.ensemble_bounds[1],
    }


def make_grader(
    task_name: str,
    *,
    runner: ShellRunner | None = None,
    n_ensemble: int = 1000,
    repeats: int = 5,
    timeout_s: float = 240.0,
    gold_override: list[list[float]] | dict[str, Any] | None = None,
    require_full_trajectory: bool = False,
):
    task = TASKS[task_name]
    cached_gold: dict[str, dict[str, Any]] = {}
    turn: asyncio.Lock | None = None

    async def grade(result: RunResult | Any) -> Grade:
        nonlocal turn
        if turn is None:
            turn = asyncio.Lock()
        async with turn:
            return await _grade_one(Path(result.workspace).resolve())

    async def _grade_one(ws: Path) -> Grade:
        cand = ws / DELIVERABLE
        if not cand.is_file():
            return Grade(0.0, f"no {DELIVERABLE} in the workspace")

        code = cand.read_text(encoding="utf-8", errors="replace")
        bad = forbidden_construct(code)
        if bad:
            return Grade(0.0, f"forbidden construct `{bad}` in {DELIVERABLE}")

        if "gold" not in cached_gold:
            if gold_override is not None:
                cached_gold["gold"] = _normalize_gold(gold_override, task)
            else:
                scratch = Path(os.environ["MESH_RUN_SCRATCH"]) if os.environ.get("MESH_RUN_SCRATCH") else None
                cached_gold["gold"] = await asyncio.to_thread(compute_omc_gold, task, scratch)
        gold = cached_gold["gold"]

        eval_dir = ws / ".mesh" / "grade"
        eval_dir.mkdir(parents=True, exist_ok=True)
        worker_copy = eval_dir / "eval_worker.py"
        payload_json = eval_dir / "payload.json"
        result_json = eval_dir / "result.json"
        shutil.copyfile(EVAL_WORKER_PY, worker_copy)
        payload = build_worker_payload(
            cand, result_json, task, gold, n_ensemble=n_ensemble, repeats=repeats
        )
        payload_json.write_text(json.dumps(payload), encoding="utf-8")
        try:
            if runner is not None:
                r = await runner.run(f"python {worker_copy} {payload_json}", ws, timeout_s)
                if r.timed_out:
                    return Grade(0.0, f"{DELIVERABLE} timed out after {timeout_s:.0f}s")
                exit_code, combined_out = r.exit_code, r.output.strip()
            else:
                proc = await asyncio.create_subprocess_exec(
                    sys.executable, str(worker_copy), str(payload_json),
                    cwd=ws, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                )
                try:
                    out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.communicate()
                    return Grade(0.0, f"{DELIVERABLE} timed out after {timeout_s:.0f}s")
                exit_code = proc.returncode
                combined_out = (out_b.decode("utf-8", "replace") + "\n" + err_b.decode("utf-8", "replace")).strip()

            report: dict[str, Any] | None = None
            if result_json.is_file():
                try:
                    report = json.loads(result_json.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    report = None
            if report is None:
                lines = [ln for ln in combined_out.splitlines() if ln.strip().startswith("{")]
                if lines:
                    try:
                        report = json.loads(lines[-1])
                    except json.JSONDecodeError:
                        report = None

            if exit_code != 0 or report is None:
                return Grade(0.0, f"{DELIVERABLE} failed (exit {exit_code}): {combined_out[-400:]}")

            return evaluate_worker_report(
                report,
                task,
                gold,
                n_ensemble=n_ensemble,
                require_full_trajectory=require_full_trajectory,
            )
        finally:
            shutil.rmtree(eval_dir, ignore_errors=True)

    return grade
