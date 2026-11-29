"""Structure-aware fused JAX scan reference solver for Tier 3 (`CryoHDTColumn16.mo`)."""

from __future__ import annotations

import os
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

N = 16
M_HOLDUP = jnp.array([4.0] + [1.0] * 14 + [6.0], dtype=jnp.float64)
INV_M = 1.0 / M_HOLDUP
STAGE_IDX = jnp.arange(N, dtype=jnp.float64)
V_FLOOD = 2.15


LN10 = 2.302585092994046
MMHG_TO_BAR = 1.01325 / 760.0


def _psat_bar_and_deriv(t: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Primary-source liquid vapor pressures (bar) & dP/dT for n-H2, HD, T2 (T in K)."""
    inv_h2 = 1.0 / (t + 7.726)
    p1 = jnp.power(10.0, 3.54314 - 99.395 * inv_h2)
    dp1 = p1 * LN10 * (99.395 * inv_h2 * inv_h2)

    inv_t = 1.0 / t
    inv_t2 = inv_t * inv_t
    p2 = MMHG_TO_BAR * jnp.power(10.0, 5.04964 - 55.2495 * inv_t + 0.01479 * t)
    dp2 = p2 * LN10 * (55.2495 * inv_t2 + 0.01479)

    dt25 = t - 25.0
    p3 = MMHG_TO_BAR * jnp.power(10.0, 6.0334 - 78.925 * inv_t + 2.0e-4 * dt25 * dt25)
    dp3 = p3 * LN10 * (78.925 * inv_t2 + 4.0e-4 * dt25)
    return p1, p2, p3, dp1, dp2, dp3


@jax.custom_jvp
def solve_bubble_temp(x_h2: jax.Array, x_hd: jax.Array, p_stage: jax.Array) -> jax.Array:
    x_t2 = 1.0 - x_h2 - x_hd
    t = jnp.full_like(p_stage, 22.0)
    for _ in range(9):
        p1, p2, p3, dp1, dp2, dp3 = _psat_bar_and_deriv(t)
        f = x_h2 * p1 + x_hd * p2 + x_t2 * p3 - p_stage
        df = x_h2 * dp1 + x_hd * dp2 + x_t2 * dp3
        t = t - f / df
    return t


@solve_bubble_temp.defjvp
def _bubble_jvp(primals, tangents):
    x_h2, x_hd, p_stage = primals
    dx_h2, dx_hd, dp_stage = tangents
    t = solve_bubble_temp(x_h2, x_hd, p_stage)
    x_t2 = 1.0 - x_h2 - x_hd
    p1, p2, p3, dp1, dp2, dp3 = _psat_bar_and_deriv(t)
    df_dt = x_h2 * dp1 + x_hd * dp2 + x_t2 * dp3
    dt = (dp_stage - (p1 - p3) * dx_h2 - (p2 - p3) * dx_hd) / df_dt
    return t, dt


def _rhs_single(t: jax.Array, y: jax.Array, p: jax.Array) -> jax.Array:
    v_boil, d_rec_frac, dp_tray, p_top = p[0], p[1], p[2], p[3]
    x_h2 = y[:N]
    x_hd = y[N:]

    v_eff = v_boil * (1.0 + 0.08 * jnp.sin(0.25 * t))
    dv = v_eff - V_FLOOD
    dv_pos = 0.5 * (dv + jnp.sqrt(dv * dv + 1.0e-8))
    eta = 0.92 / (1.0 + 1.8 * dv_pos * dv_pos)
    d_rec = d_rec_frac * v_eff
    l_rect = v_eff - d_rec

    p_stage = p_top + STAGE_IDX * dp_tray
    t_stage = solve_bubble_temp(x_h2, x_hd, p_stage)
    psat_h2, psat_hd, _, _, _, _ = _psat_bar_and_deriv(t_stage)

    yh2 = (1.0 - eta) * x_h2 + eta * x_h2 * psat_h2 / p_stage
    yhd = (1.0 - eta) * x_hd + eta * x_hd * psat_hd / p_stage

    def species_flux(x, yv):
        d_top = v_eff * yv[1] - v_eff * x[0]
        d_rect = l_rect * x[0:6] + v_eff * yv[2:8] - l_rect * x[1:7] - v_eff * yv[1:7]
        d_feed = l_rect * x[6] + d_rec * x[0] + v_eff * yv[8] - v_eff * x[7] - v_eff * yv[7]
        d_strip = v_eff * x[7:14] + v_eff * yv[9:16] - v_eff * x[8:15] - v_eff * yv[8:15]
        d_bot = v_eff * x[14] - v_eff * yv[15]
        return jnp.concatenate([jnp.array([d_top]), d_rect, jnp.array([d_feed]), d_strip, jnp.array([d_bot])]) * INV_M

    return jnp.concatenate([species_flux(x_h2, yh2), species_flux(x_hd, yhd)])


def _obs_single(y: jax.Array, p: jax.Array) -> jax.Array:
    x_h2 = y[:N]
    x_hd = y[N:]
    x_t2 = 1.0 - x_h2 - x_hd
    p_stage = p[3] + STAGE_IDX * p[2]
    t_stage = solve_bubble_temp(x_h2, x_hd, p_stage)
    tot_h2 = jnp.sum(M_HOLDUP * x_h2)
    tot_hd = jnp.sum(M_HOLDUP * x_hd)
    tot_t2 = jnp.sum(M_HOLDUP * x_t2)
    return jnp.array([x_h2[0], x_t2[15], t_stage[0], t_stage[15], tot_h2, tot_hd, tot_t2])


N_STEPS = 500
DT = 25.0 / N_STEPS


def _integrate_single(y0: jax.Array, p: jax.Array) -> jax.Array:
    def body(y, step_idx):
        t = step_idx * DT
        k1 = _rhs_single(t, y, p)
        k2 = _rhs_single(t + 0.5 * DT, y + 0.5 * DT * k1, p)
        k3 = _rhs_single(t + 0.5 * DT, y + 0.5 * DT * k2, p)
        k4 = _rhs_single(t + DT, y + DT * k3, p)
        return y + (DT / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), None

    y_end, _ = jax.lax.scan(body, y0, jnp.arange(N_STEPS, dtype=jnp.float64))
    return _obs_single(y_end, p)


def _integrate_traj_single(y0: jax.Array, p: jax.Array, t_eval: jax.Array) -> jax.Array:
    def body(y, step_idx):
        t = step_idx * DT
        k1 = _rhs_single(t, y, p)
        k2 = _rhs_single(t + 0.5 * DT, y + 0.5 * DT * k1, p)
        k3 = _rhs_single(t + 0.5 * DT, y + 0.5 * DT * k2, p)
        k4 = _rhs_single(t + DT, y + DT * k3, p)
        y_next = y + (DT / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y_next, y_next

    _, ys_steps = jax.lax.scan(body, y0, jnp.arange(N_STEPS, dtype=jnp.float64))
    ys_all = jnp.concatenate([y0[None, :], ys_steps], axis=0)  # (N_STEPS + 1, 32)
    f_idx = jnp.clip(t_eval / DT, 0.0, float(N_STEPS))
    i0 = jnp.floor(f_idx).astype(jnp.int32)
    i1 = jnp.minimum(i0 + 1, N_STEPS)
    alpha = (f_idx - i0)[:, None]
    y_interp = ys_all[i0] * (1.0 - alpha) + ys_all[i1] * alpha
    return jax.vmap(lambda yk: _obs_single(yk, p))(y_interp)


_SOLVE_BATCH_JIT = jax.jit(jax.vmap(_integrate_single, in_axes=(0, 0)))
_TRAJ_BATCH_JIT = jax.jit(jax.vmap(_integrate_traj_single, in_axes=(0, 0, None)))


def forward_ensemble(y0_batch: np.ndarray, p_batch: np.ndarray) -> jax.Array:
    return _SOLVE_BATCH_JIT(jnp.asarray(y0_batch, dtype=jnp.float64), jnp.asarray(p_batch, dtype=jnp.float64))


def forward_trajectory(y0_batch: np.ndarray, p_batch: np.ndarray, t_eval: np.ndarray) -> jax.Array:
    return _TRAJ_BATCH_JIT(
        jnp.asarray(y0_batch, dtype=jnp.float64),
        jnp.asarray(p_batch, dtype=jnp.float64),
        jnp.asarray(t_eval, dtype=jnp.float64),
    )


def differentiable_closure(y0_batch: np.ndarray, p_ref_batch: np.ndarray):
    y0_j = jnp.asarray(y0_batch, dtype=jnp.float64)
    return lambda p_jax: _SOLVE_BATCH_JIT(y0_j, p_jax)
