"""Fair hardware & algorithm baselines for Tier 2 (ORNL TRANSFORM Simple_HX + Sieverts permeator).

Benchmarks the EXACT same 15-state ODE (100-step fixed RK4 + 8-iter Newton Sieverts root solve)
across:
  1. C++17 OpenMP (1 thread & multi-thread EPYC CPU) via g++ -O3 -march=native -fopenmp
  2. JAX-CPU (EPYC CPU, XLA JIT compile time and warm execution time reported separately)
  3. Clean human-written fixed-step RK4 JAX-GPU (1x A100, compile & warm time separately)
  4. Swarm Tier 2 winner (`tier2_transform_hx/gen-2/run-1/solver_jax.py`) on 1x A100
  5. Hand-written adaptive Rosenbrock reference (`references/tier2_transform_hx.py`, `rodas5p_replay`)

Cleanly separates:
  - Algorithm speedup: adaptive Rosenbrock (`rodas5p_replay`) vs. 100-step fixed RK4
  - Hardware speedup: C++ OpenMP (1-core & N-core EPYC) & JAX-CPU vs. 1x A100 GPU
  - Agent vs. clean human fixed-RK4 JAX parity
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("GRADSOLVE_X64", "1")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "examples" / "modelica_jax"))

from tasks import TASKS  # noqa: E402

# Exact Tier 2 physical constants (TRANSFORM Simple_HX, nV=6, counterCurrent=true)
CP1, CV1, RHO1 = 188.0, 141.0, 9637.0
CP2, CV2, RHO2 = 2380.0, 1785.0, 1948.0
VZONE = 0.12 / 6.0
CAP1 = RHO1 * VZONE * CV1
CAP2 = RHO2 * VZONE * CV2
UA6 = 48000.0 / 6.0
T_STOP = 30.0
N_STEPS = 100
DT = T_STOP / N_STEPS

BATCH_SIZES = [1, 16, 64, 256, 1000, 10000]

_CPP_SOURCE = r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <algorithm>
#include <omp.h>

static constexpr double CP1 = 188.0, CV1 = 141.0, RHO1 = 9637.0;
static constexpr double CP2 = 2380.0, CV2 = 1785.0, RHO2 = 1948.0;
static constexpr double VZONE = 0.12 / 6.0;
static constexpr double CAP1 = RHO1 * VZONE * CV1;
static constexpr double CAP2 = RHO2 * VZONE * CV2;
static constexpr double UA6 = 48000.0 / 6.0;
static constexpr double T_STOP = 30.0;
static constexpr int N_STEPS = 100;
static constexpr double DT = T_STOP / N_STEPS;

static inline double solve_j(double target) {
    double j = target / (1.0 + 0.45 * std::fabs(target) + 0.25 * target * target);
    for (int it = 0; it < 8; ++it) {
        double aj = std::fabs(j);
        double g = j + 0.45 * j * aj + 0.25 * j * j * j;
        double gp = 1.0 + 0.9 * aj + 0.75 * j * j;
        j -= (g - target) / gp;
    }
    return j;
}

static inline void rhs(double t, const double* y, const double* p, double* dy) {
    double m_pbli = p[0], m_flibe = p[1], t_in_pbli = p[2], u_vac = p[3];
    double m1 = (m_pbli >= 15.0) ? m_pbli : (15.0 + 0.15 * (m_pbli - 15.0));
    double m2 = (m_flibe >= 3.0) ? m_flibe : (3.0 + 0.15 * (m_flibe - 3.0));
    double tup0 = t_in_pbli + 18.0 * std::sin(0.2 * t);

    double k_sum = 0.0;
    for (int i = 0; i < 6; ++i) {
        double up1 = (i == 0) ? tup0 : y[i - 1];
        double q1 = UA6 * (y[i] - y[6 + (5 - i)]);
        dy[i] = (m1 * CP1 * (up1 - y[i]) - q1) / CAP1;
        k_sum += 0.22 * std::exp(-3400.0 / y[i]);
    }
    for (int i = 0; i < 6; ++i) {
        double up2 = (i == 0) ? 865.0 : y[6 + i - 1];
        double q2 = UA6 * (y[5 - i] - y[6 + i]);
        dy[6 + i] = (m2 * CP2 * (up2 - y[6 + i]) + q2) / CAP2;
    }
    double k_bar = k_sum / 6.0;
    double j = solve_j(u_vac * k_bar * y[12]);
    dy[12] = -j;
    dy[13] = j - 0.06 * y[13];
    dy[14] = 0.06 * y[13];
}

static inline void forward_one(const double* y0, const double* p, double* obs) {
    double y[15], yt[15], k1[15], k2[15], k3[15], k4[15];
    for (int i = 0; i < 15; ++i) y[i] = y0[i];
    for (int s = 0; s < N_STEPS; ++s) {
        double t = s * DT;
        rhs(t, y, p, k1);
        for (int i = 0; i < 15; ++i) yt[i] = y[i] + 0.5 * DT * k1[i];
        rhs(t + 0.5 * DT, yt, p, k2);
        for (int i = 0; i < 15; ++i) yt[i] = y[i] + 0.5 * DT * k2[i];
        rhs(t + 0.5 * DT, yt, p, k3);
        for (int i = 0; i < 15; ++i) yt[i] = y[i] + DT * k3[i];
        rhs(t + DT, yt, p, k4);
        for (int i = 0; i < 15; ++i) {
            y[i] += (DT / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    double q_sum = 0.0;
    for (int i = 0; i < 6; ++i) q_sum += UA6 * (y[i] - y[6 + (5 - i)]);
    obs[0] = q_sum * 1e-6;
    obs[1] = y[5];
    obs[2] = y[11];
    obs[3] = y[12];
    obs[4] = y[13];
    obs[5] = y[14];
}

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    int B = std::atoi(argv[1]);
    int repeats = std::atoi(argv[2]);
    const char* in_path = argv[3];
    const char* out_path = argv[4];

    std::vector<double> y0(B * 15), p(B * 4), obs(B * 6);
    FILE* fin = std::fopen(in_path, "rb");
    if (!fin) return 3;
    if (std::fread(y0.data(), sizeof(double), B * 15, fin) != (size_t)(B * 15)) return 4;
    if (std::fread(p.data(), sizeof(double), B * 4, fin) != (size_t)(B * 4)) return 5;
    std::fclose(fin);

    // Warmup
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        forward_one(&y0[b * 15], &p[b * 4], &obs[b * 6]);
    }

    std::vector<double> times;
    times.reserve(repeats);
    for (int r = 0; r < repeats; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        #pragma omp parallel for schedule(static)
        for (int b = 0; b < B; ++b) {
            forward_one(&y0[b * 15], &p[b * 4], &obs[b * 6]);
        }
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    double med = times[repeats / 2];

    FILE* fout = std::fopen(out_path, "wb");
    if (!fout) return 6;
    std::fwrite(obs.data(), sizeof(double), B * 6, fout);
    std::fclose(fout);

    std::printf("%.9f\n", med);
    return 0;
}
"""


@jax.custom_jvp
def _solve_j_jax(target: jax.Array) -> jax.Array:
    j = target / (1.0 + 0.45 * jnp.abs(target) + 0.25 * target * target)
    for _ in range(8):
        aj = jnp.abs(j)
        g = j + 0.45 * j * aj + 0.25 * j * j * j
        gp = 1.0 + 0.9 * aj + 0.75 * j * j
        j = j - (g - target) / gp
    return j


@_solve_j_jax.defjvp
def _solve_j_jax_jvp(primals, tangents):
    (target,), (dtarget,) = primals, tangents
    j = _solve_j_jax(target)
    gp = 1.0 + 0.9 * jnp.abs(j) + 0.75 * j * j
    return j, dtarget / gp


def _human_rk4_one(y0: jax.Array, p: jax.Array) -> jax.Array:
    m_pbli, m_flibe, t_in_pbli, u_vac = p[0], p[1], p[2], p[3]
    m1 = jnp.where(m_pbli >= 15.0, m_pbli, 15.0 + 0.15 * (m_pbli - 15.0))
    m2 = jnp.where(m_flibe >= 3.0, m_flibe, 3.0 + 0.15 * (m_flibe - 3.0))

    def rhs(t: jax.Array, y: jax.Array) -> jax.Array:
        t1, t2 = y[0:6], y[6:12]
        n_loop, n_perm = y[12], y[13]
        t1_in = t_in_pbli + 18.0 * jnp.sin(0.2 * t)
        t1_prev = jnp.concatenate([t1_in[None], t1[:-1]])
        t2_prev = jnp.concatenate([jnp.array([865.0], dtype=jnp.float64), t2[:-1]])
        q = UA6 * (t1 - t2[::-1])
        dt1 = (m1 * CP1 * (t1_prev - t1) - q) / CAP1
        dt2 = (m2 * CP2 * (t2_prev - t2) + q[::-1]) / CAP2
        k_bar = jnp.mean(0.22 * jnp.exp(-3400.0 / t1))
        j = _solve_j_jax(u_vac * k_bar * n_loop)
        return jnp.concatenate([dt1, dt2, jnp.array([-j, j - 0.06 * n_perm, 0.06 * n_perm])])

    def step(y: jax.Array, idx: jax.Array):
        t = idx * DT
        k1 = rhs(t, y)
        k2 = rhs(t + 0.5 * DT, y + 0.5 * DT * k1)
        k3 = rhs(t + 0.5 * DT, y + 0.5 * DT * k2)
        k4 = rhs(t + DT, y + DT * k3)
        return y + (DT / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), None

    y_end, _ = jax.lax.scan(step, y0, jnp.arange(N_STEPS, dtype=jnp.float64))
    t1, t2 = y_end[0:6], y_end[6:12]
    q_mw = jnp.sum(UA6 * (t1 - t2[::-1])) * 1.0e-6
    return jnp.array([q_mw, t1[5], t2[5], y_end[12], y_end[13], y_end[14]])


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_batch(task, b: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261123 + b)
    lo = np.array(task.ensemble_bounds[0], dtype=np.float64)
    hi = np.array(task.ensemble_bounds[1], dtype=np.float64)
    p = rng.uniform(lo, hi, size=(b, len(lo)))
    y0 = np.tile(np.array(task.y0_default, dtype=np.float64), (b, 1))
    return y0, p


def _bench_jax_kernel(vmap_fn, device, batches: dict[int, tuple[np.ndarray, np.ndarray]], repeats: int) -> dict[str, Any]:
    out: dict[str, Any] = {"batches": {}, "ref_out_1000": None}
    for b, (y0_np, p_np) in batches.items():
        # Fresh jit per batch size so compile time is measured cleanly for each static shape
        fn = jax.jit(vmap_fn, device=device)
        y0_d = jax.device_put(jnp.asarray(y0_np, dtype=jnp.float64), device)
        p_d = jax.device_put(jnp.asarray(p_np, dtype=jnp.float64), device)
        t_c0 = time.perf_counter()
        res0 = fn(y0_d, p_d)
        jax.block_until_ready(res0)
        compile_and_first_s = time.perf_counter() - t_c0

        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            r = fn(y0_d, p_d)
            jax.block_until_ready(r)
            times.append(time.perf_counter() - t0)
        warm_med = float(statistics.median(times))
        out["batches"][str(b)] = {
            "compile_plus_first_s": round(compile_and_first_s, 5),
            "jit_compile_est_s": round(max(compile_and_first_s - warm_med, 0.0), 5),
            "warm_median_s": round(warm_med, 6),
            "warm_ms": round(warm_med * 1e3, 4),
            "traj_per_sec": round(b / max(warm_med, 1e-9), 1),
        }
        if b == 1000:
            out["ref_out_1000"] = np.asarray(res0)

    # 64-trajectory reverse-mode gradient pass
    y0_64, p_64 = batches[64]
    y0_d = jax.device_put(jnp.asarray(y0_64, dtype=jnp.float64), device)
    p_d = jax.device_put(jnp.asarray(p_64, dtype=jnp.float64), device)

    def loss_64(pm):
        return jnp.sum(vmap_fn(y0_d, pm) ** 2)

    g_fn = jax.jit(jax.grad(loss_64), device=device)
    tc0 = time.perf_counter()
    g0 = g_fn(p_d)
    jax.block_until_ready(g0)
    g_compile_first = time.perf_counter() - tc0
    g_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        g = g_fn(p_d)
        jax.block_until_ready(g)
        g_times.append(time.perf_counter() - t0)
    g_med = float(statistics.median(g_times))
    out["grad_64"] = {
        "compile_plus_first_s": round(g_compile_first, 5),
        "jit_compile_est_s": round(max(g_compile_first - g_med, 0.0), 5),
        "warm_median_s": round(g_med, 6),
        "warm_ms": round(g_med * 1e3, 4),
    }
    return out


def _bench_cpp_openmp(
    batches: dict[int, tuple[np.ndarray, np.ndarray]],
    thread_counts: list[int],
    repeats: int,
) -> tuple[dict[str, Any], np.ndarray | None]:
    gpp = shutil.which("g++")
    if not gpp:
        return {"error": "g++ not found"}, None

    tmp = Path(tempfile.mkdtemp(prefix="tier2-cpp-"))
    try:
        src = tmp / "tier2_rk4.cpp"
        exe = tmp / "tier2_rk4"
        src.write_text(_CPP_SOURCE, encoding="utf-8")
        tc0 = time.perf_counter()
        comp = subprocess.run(
            [gpp, "-O3", "-march=native", "-fopenmp", "-std=c++17", str(src), "-o", str(exe)],
            capture_output=True, text=True, check=True,
        )
        compile_s = time.perf_counter() - tc0

        results: dict[str, Any] = {
            "compiler": gpp,
            "flags": "-O3 -march=native -fopenmp -std=c++17",
            "compile_s": round(compile_s, 4),
            "by_threads": {},
        }
        cpp_out_1000 = None
        for n_thr in thread_counts:
            env = dict(os.environ)
            env["OMP_NUM_THREADS"] = str(n_thr)
            env["OMP_PROC_BIND"] = "true"
            env["OMP_PLACES"] = "cores"
            t_map: dict[str, Any] = {}
            for b, (y0_np, p_np) in batches.items():
                in_p = tmp / f"in_{b}.bin"
                out_p = tmp / f"out_{b}.bin"
                with open(in_p, "wb") as fh:
                    fh.write(np.ascontiguousarray(y0_np, dtype=np.float64).tobytes())
                    fh.write(np.ascontiguousarray(p_np, dtype=np.float64).tobytes())
                r = subprocess.run(
                    [str(exe), str(b), str(repeats), str(in_p), str(out_p)],
                    env=env, capture_output=True, text=True, check=True,
                )
                med = float(r.stdout.strip().splitlines()[-1])
                t_map[str(b)] = {
                    "warm_median_s": round(med, 6),
                    "warm_ms": round(med * 1e3, 4),
                    "traj_per_sec": round(b / max(med, 1e-9), 1),
                }
                if b == 1000 and cpp_out_1000 is None:
                    cpp_out_1000 = np.frombuffer(out_p.read_bytes(), dtype=np.float64).reshape(1000, 6).copy()
            results["by_threads"][str(n_thr)] = t_map
        return results, cpp_out_1000
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="JSON output path")
    ap.add_argument("--repeats", type=int, default=7)
    args = ap.parse_args()

    task = TASKS["tier2_transform_hx"]
    batches = {b: _make_batch(task, b) for b in BATCH_SIZES}

    n_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    thread_counts = sorted(set([1, min(8, n_cpus), n_cpus]))
    print(f"=== Tier 2 Fair Hardware & Algorithm Baselines (CPUs={n_cpus}, JAX devices={jax.devices()}) ===", flush=True)

    # 1. C++17 OpenMP on EPYC CPU
    print(f"\n[1/5] C++17 OpenMP (threads={thread_counts})...", flush=True)
    cpp_res, cpp_out_1000 = _bench_cpp_openmp(batches, thread_counts, args.repeats)
    print(json.dumps(cpp_res, indent=2), flush=True)

    # 2. JAX-CPU (human fixed-step RK4, same equations)
    cpu_dev = jax.devices("cpu")[0]
    print(f"\n[2/5] JAX-CPU ({cpu_dev})...", flush=True)
    jax_cpu_res = _bench_jax_kernel(jax.vmap(_human_rk4_one), cpu_dev, batches, args.repeats)
    jax_cpu_out_1000 = jax_cpu_res.pop("ref_out_1000")
    print(json.dumps(jax_cpu_res, indent=2), flush=True)

    # 3. Human fixed-step RK4 on JAX-GPU
    gpu_devs = [d for d in jax.devices() if d.platform == "gpu"]
    jax_gpu_human = None
    swarm_gpu = None
    adaptive_gpu = None
    parity: dict[str, float] = {}

    if gpu_devs:
        gpu_dev = gpu_devs[0]
        print(f"\n[3/5] Clean Human Fixed-Step RK4 JAX-GPU ({gpu_dev})...", flush=True)
        jax_gpu_human = _bench_jax_kernel(jax.vmap(_human_rk4_one), gpu_dev, batches, args.repeats)
        human_gpu_out_1000 = jax_gpu_human.pop("ref_out_1000")
        print(json.dumps(jax_gpu_human, indent=2), flush=True)

        # 4. Swarm Tier 2 winner on JAX-GPU
        swarm_path = REPO_ROOT / "results" / "modelica_jax" / "tier2_transform_hx" / "gen-2" / "run-1" / "solver_jax.py"
        print(f"\n[4/5] Swarm Tier 2 Winner JAX-GPU ({swarm_path.name})...", flush=True)
        swarm_mod = _load_mod("swarm_t2", swarm_path)
        swarm_gpu = _bench_jax_kernel(jax.vmap(swarm_mod._forward_one), gpu_dev, batches, args.repeats)
        swarm_gpu_out_1000 = swarm_gpu.pop("ref_out_1000")
        print(json.dumps(swarm_gpu, indent=2), flush=True)

        # 5. Hand-written adaptive Rosenbrock reference (`rodas5p_replay`) on JAX-GPU
        ref_path = REPO_ROOT / "examples" / "modelica_jax" / "references" / "tier2_transform_hx.py"
        print(f"\n[5/5] Adaptive Rosenbrock JAX-GPU Reference (`rodas5p_replay`)...", flush=True)
        ref_mod = _load_mod("ref_t2", ref_path)
        adapt_batches = {}
        for b in [1, 16, 64, 256, 1000]:
            y0_np, p_np = batches[b]
            tc0 = time.perf_counter()
            r0 = ref_mod.forward_ensemble(y0_np, p_np)
            jax.block_until_ready(r0)
            c0 = time.perf_counter() - tc0
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                r = ref_mod.forward_ensemble(y0_np, p_np)
                jax.block_until_ready(r)
                ts.append(time.perf_counter() - t0)
            med = float(statistics.median(ts))
            adapt_batches[str(b)] = {
                "compile_plus_first_s": round(c0, 5),
                "warm_median_s": round(med, 6),
                "warm_ms": round(med * 1e3, 4),
                "traj_per_sec": round(b / max(med, 1e-9), 1),
            }
        # 64-grad adaptive
        y0_64, p_64 = batches[64]
        cl_ad = ref_mod.differentiable_closure(y0_64, p_64)
        p_64_j = jnp.asarray(p_64, dtype=jnp.float64)
        g_ad = jax.jit(jax.grad(lambda pm: jnp.sum(cl_ad(pm) ** 2)))
        tc0 = time.perf_counter()
        jax.block_until_ready(g_ad(p_64_j))
        gc0 = time.perf_counter() - tc0
        gts = []
        for _ in range(3):
            t0 = time.perf_counter()
            jax.block_until_ready(g_ad(p_64_j))
            gts.append(time.perf_counter() - t0)
        gmed = float(statistics.median(gts))
        adaptive_gpu = {
            "batches": adapt_batches,
            "grad_64": {
                "compile_plus_first_s": round(gc0, 5),
                "warm_median_s": round(gmed, 6),
                "warm_ms": round(gmed * 1e3, 4),
            },
        }
        print(json.dumps(adaptive_gpu, indent=2), flush=True)

        # Verify exact numerical equivalence across all fixed-RK4 implementations (1,000 trajectories)
        denom = np.maximum(np.abs(human_gpu_out_1000), 1e-9)
        parity["swarm_vs_human_gpu_max_rel_diff"] = float(np.max(np.abs(swarm_gpu_out_1000 - human_gpu_out_1000) / denom))
        parity["jax_cpu_vs_human_gpu_max_rel_diff"] = float(np.max(np.abs(jax_cpu_out_1000 - human_gpu_out_1000) / denom))
        if cpp_out_1000 is not None:
            parity["cpp_openmp_vs_human_gpu_max_rel_diff"] = float(np.max(np.abs(cpp_out_1000 - human_gpu_out_1000) / denom))
        print("\nParity checks (1,000 trajectories):", json.dumps(parity, indent=2), flush=True)
        for k, v in parity.items():
            assert v < 1e-10, f"Parity mismatch {k}: {v}"

    summary = {
        "host": platform.node(),
        "cpu_count_allocated": n_cpus,
        "jax_devices": [str(d) for d in jax.devices()],
        "equations": "ORNL TRANSFORM Simple_HX (nV=6, counterCurrent) + Arrhenius/Sieverts permeator, 15 states, 100-step RK4 + 8-iter Newton",
        "batch_sizes": BATCH_SIZES,
        "parity_1000_max_rel_diff": parity,
        "cpp_openmp_cpu": cpp_res,
        "jax_cpu_rk4": jax_cpu_res,
        "jax_gpu_human_rk4": jax_gpu_human,
        "jax_gpu_swarm_rk4": swarm_gpu,
        "jax_gpu_adaptive_rodas5p": adaptive_gpu,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved fair baseline results to {out_p}", flush=True)

    print("\nTIER2_HARDWARE_BASELINES_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
