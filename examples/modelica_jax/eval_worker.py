"""Subprocess worker executing a candidate `solver_jax.py` on public inputs ONLY.

Security / isolation invariant:
  - Receives ZERO OpenModelica (`gold`) reference values or grading thresholds.
  - Evaluates the candidate solver and writes raw numerical outputs (final observables,
    optional full trajectory, ensemble conservation tail, adjoint/FD/probe Jacobians,
    and timings) to `result_path` for verification in the trusted parent process (`grader.py`).
"""

from __future__ import annotations

import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["JAX_ENABLE_X64"] = "1"
os.environ.setdefault("GRADSOLVE_X64", "1")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)


def _emit(result_path: Path | None, obj: dict) -> None:
    text = json.dumps(obj)
    if result_path is not None:
        result_path.write_text(text, encoding="utf-8")
        print(json.dumps({"ok": bool(obj.get("ok")), "stage": obj.get("stage", "done")}))
    else:
        print(text)


def main() -> None:
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    result_path = Path(payload["result_path"]) if payload.get("result_path") else None
    cand_path = Path(payload["candidate"]).resolve()

    spec = importlib.util.spec_from_file_location("candidate_solver", cand_path)
    if spec is None or spec.loader is None:
        _emit(result_path, {"ok": False, "stage": "compile", "reason": "could not load solver_jax.py"})
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for fn in ("forward_ensemble", "differentiable_closure"):
        if not hasattr(mod, fn):
            _emit(result_path, {"ok": False, "stage": "compile", "reason": f"missing `{fn}` in solver_jax.py"})
            return

    y0_default = np.array(payload["y0_default"], dtype=np.float64)
    p_test = np.array(payload["test_cases"], dtype=np.float64)
    n_obs = int(payload["n_obs"])
    n_test = len(p_test)
    y0_test = np.tile(y0_default, (n_test, 1))

    # Gate 1: Forward evaluation on held-out parameter cases
    obs_got = np.asarray(mod.forward_ensemble(y0_test, p_test))
    expected_shape = (n_test, n_obs)
    if obs_got.shape != expected_shape:
        _emit(result_path, {
            "ok": False, "stage": "compile",
            "reason": f"forward_ensemble returned shape {obs_got.shape}, expected {expected_shape}",
        })
        return
    if obs_got.dtype != np.float64:
        _emit(result_path, {
            "ok": False, "stage": "compile",
            "reason": f"forward_ensemble returned dtype {obs_got.dtype}, expected float64",
        })
        return
    if not np.all(np.isfinite(obs_got)):
        _emit(result_path, {"ok": False, "stage": "compile", "reason": "forward_ensemble produced NaN or Inf"})
        return

    # Optional full-trajectory evaluation across [0, t_end]
    obs_traj_list = None
    t_grid = payload.get("t_grid")
    if t_grid and hasattr(mod, "forward_trajectory"):
        t_eval = np.array(t_grid, dtype=np.float64)
        traj_arr = np.asarray(mod.forward_trajectory(y0_test, p_test, t_eval))
        if traj_arr.dtype != np.float64:
            _emit(result_path, {
                "ok": False, "stage": "compile",
                "reason": f"forward_trajectory returned dtype {traj_arr.dtype}, expected float64",
            })
            return
        if not np.all(np.isfinite(traj_arr)):
            _emit(result_path, {"ok": False, "stage": "compile", "reason": "forward_trajectory produced NaN or Inf"})
            return
        obs_traj_list = traj_arr.tolist()

    # Ensemble evaluation (raw last-3 species observables returned to parent for conservation audit)
    n_ens = int(payload["n_ensemble"])
    rng = np.random.default_rng(20261123)
    lo = np.array(payload["bounds_lo"], dtype=np.float64)
    hi = np.array(payload["bounds_hi"], dtype=np.float64)
    p_ens = rng.uniform(lo, hi, size=(n_ens, len(lo)))
    y0_ens = np.tile(y0_default, (n_ens, 1))

    out_cold = mod.forward_ensemble(y0_ens, p_ens)
    jax.block_until_ready(out_cold)
    ens_np = np.asarray(out_cold)
    if ens_np.shape != (n_ens, n_obs) or not np.all(np.isfinite(ens_np)):
        _emit(result_path, {"ok": False, "stage": "conservation", "reason": "1,000-ensemble produced invalid shape or NaN/Inf"})
        return

    fwd_times = []
    for _ in range(int(payload["repeats"])):
        t0 = time.perf_counter()
        o = mod.forward_ensemble(y0_ens, p_ens)
        jax.block_until_ready(o)
        fwd_times.append(time.perf_counter() - t0)
    t_fwd_med = float(statistics.median(fwd_times))

    # Differentiable closure & sensitivity arrays (all verified against thresholds & omc in trusted parent)
    cl = mod.differentiable_closure(y0_test, p_test)
    p_test_j = jnp.asarray(p_test, dtype=jnp.float64)
    obs_cl = np.asarray(cl(p_test_j))
    if obs_cl.shape != expected_shape or not np.all(np.isfinite(obs_cl)):
        _emit(result_path, {"ok": False, "stage": "adjoint", "reason": "differentiable_closure returned invalid shape or NaN/Inf"})
        return

    # Normalize scalar test objective using candidate outputs alone (zero gold information in worker)
    obs_scale_np = np.maximum(np.mean(np.abs(obs_got), axis=0), 1.0e-3)
    obs_scale = jnp.asarray(obs_scale_np, dtype=jnp.float64)
    weights = jnp.linspace(1.1, 2.3, n_obs, dtype=jnp.float64)
    weights_np = np.asarray(weights)

    def row_obj_fn(p_mat):
        pred = cl(p_mat) / obs_scale[None, :]
        return jnp.sum(weights[None, :] * (pred ** 2 + 0.35 * pred), axis=1)

    def obj_fn(p_mat):
        return jnp.sum(row_obj_fn(p_mat))

    grad_jit = jax.jit(jax.grad(obj_fn))
    row_obj_jit = jax.jit(row_obj_fn)
    ad_grad = np.asarray(grad_jit(p_test_j))
    if not np.all(np.isfinite(ad_grad)):
        _emit(result_path, {"ok": False, "stage": "adjoint", "reason": "jax.grad returned NaN or Inf"})
        return

    jvp_grad = np.zeros_like(ad_grad)
    jvp_fn = jax.jit(lambda pm, tang: jax.jvp(row_obj_fn, (pm,), (tang,))[1])
    for j in range(p_test.shape[1]):
        tang = np.zeros_like(p_test)
        tang[:, j] = 1.0
        jvp_grad[:, j] = np.asarray(jvp_fn(p_test_j, jnp.asarray(tang)))

    p_scales = np.maximum(np.abs(p_test), 0.1)
    cl_fd = np.zeros_like(ad_grad)
    h_cl_mat = 1.0e-5 * p_scales
    for j in range(p_test.shape[1]):
        dp = np.zeros_like(p_test)
        dp[:, j] = h_cl_mat[:, j]
        fp = np.asarray(row_obj_jit(jnp.asarray(p_test + dp)))
        fm = np.asarray(row_obj_jit(jnp.asarray(p_test - dp)))
        cl_fd[:, j] = (fp - fm) / (2.0 * h_cl_mat[:, j])

    plus_rows, minus_rows, h_fr_list = [], [], []
    for i in range(n_test):
        for j in range(p_test.shape[1]):
            h_fr = 1.0e-3 * p_scales[i, j]
            row_p = p_test[i].copy()
            row_m = p_test[i].copy()
            row_p[j] += h_fr
            row_m[j] -= h_fr
            plus_rows.append(row_p)
            minus_rows.append(row_m)
            h_fr_list.append(h_fr)

    p_pert = np.vstack([np.array(plus_rows), np.array(minus_rows)])
    y0_pert = np.tile(y0_default, (len(p_pert), 1))
    obs_pert = np.asarray(mod.forward_ensemble(y0_pert, p_pert)) / obs_scale_np[None, :]
    row_losses = np.sum(weights_np[None, :] * (obs_pert ** 2 + 0.35 * obs_pert), axis=1)
    half = len(plus_rows)
    fresh_fd = ((row_losses[:half] - row_losses[half:]) / (2.0 * np.array(h_fr_list))).reshape(ad_grad.shape)

    # Full reverse-mode observable-by-parameter Jacobian on probe cases for direct omc FD comparison
    probe_indices = [int(i) for i in payload.get("probe_indices", []) if 0 <= int(i) < n_test]
    ad_probe_jac = None
    if probe_indices:
        y0_pr = np.tile(y0_default, (len(probe_indices), 1))
        p_pr = p_test[probe_indices]
        cl_pr = mod.differentiable_closure(y0_pr, p_pr)
        p_pr_j = jnp.asarray(p_pr, dtype=jnp.float64)
        jac_o_k_j = np.asarray(jax.jit(jax.jacrev(lambda pm: jnp.sum(cl_pr(pm), axis=0)))(p_pr_j))
        ad_probe_jac = np.transpose(jac_o_k_j, (1, 0, 2)).tolist()

    # Benchmark 64-trajectory reverse-mode gradient pass
    n_g = min(64, n_ens)
    y0_g = y0_ens[:n_g]
    p_g = p_ens[:n_g]
    cl_g = mod.differentiable_closure(y0_g, p_g)
    p_g_j = jnp.asarray(p_g, dtype=jnp.float64)

    def obj_g(pm):
        pred = cl_g(pm) / obs_scale[None, :]
        return jnp.sum(weights[None, :] * (pred ** 2 + 0.35 * pred))

    g_fn = jax.jit(jax.grad(obj_g))
    jax.block_until_ready(g_fn(p_g_j))
    grad_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        gg = g_fn(p_g_j)
        jax.block_until_ready(gg)
        grad_times.append(time.perf_counter() - t0)
    t_grad_med = float(statistics.median(grad_times))

    _emit(result_path, {
        "ok": True,
        "device": jax.devices()[0].platform,
        "obs_test": obs_got.tolist(),
        "obs_traj": obs_traj_list,
        "obs_ens_tail3": ens_np[:, -3:].tolist(),
        "obs_cl": obs_cl.tolist(),
        "ad_grad": ad_grad.tolist(),
        "jvp_grad": jvp_grad.tolist(),
        "cl_fd": cl_fd.tolist(),
        "fresh_fd": fresh_fd.tolist(),
        "ad_probe_jac": ad_probe_jac,
        "t_fwd_med": t_fwd_med,
        "t_grad_med": t_grad_med,
        "t_combined": t_fwd_med + t_grad_med,
    })


if __name__ == "__main__":
    main()
