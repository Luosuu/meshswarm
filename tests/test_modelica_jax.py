"""Offline unit tests for Modelica-to-JAX standalone files, GPU runner, and grader."""

from __future__ import annotations

import ast
import asyncio
import math
import re
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MJAX = ROOT / "examples" / "modelica_jax"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MJAX))

import grader  # noqa: E402
from meshswarm.shell import ShellRunner  # noqa: E402
import tasks  # noqa: E402


class _FakeResult:
    def __init__(self, workspace: Path):
        self.workspace = workspace


class TestModelicaJaxTasks(unittest.TestCase):
    def test_standalone_files_and_three_tiers_well_formed(self) -> None:
        self.assertTrue((MJAX / "eval_worker.py").is_file())
        self.assertTrue((MJAX / "skeleton_template.py").is_file())
        self.assertTrue((MJAX / "models" / "BlanketTritiumLoop.mo").is_file())
        self.assertTrue((MJAX / "references" / "tier3_generic_baseline.py").is_file())

        self.assertEqual(
            set(tasks.TASKS.keys()),
            {"tier1_blanket_dae", "tier2_transform_hx", "tier3_hdt_column"},
        )
        for name, t in tasks.TASKS.items():
            self.assertTrue(t.model_path.is_file(), f"missing {t.model_path}")
            self.assertTrue(tasks.reference_path(name).is_file(), f"missing {tasks.reference_path(name)}")
            files = tasks.starting_files(name)
            self.assertIn(t.model_file, files)
            self.assertIn(tasks.DELIVERABLE, files)
            self.assertNotIn("__MODEL_NAME__", files[tasks.DELIVERABLE])
            self.assertEqual(len(t.y0_default), t.n_states)
            self.assertEqual(len(t.p_default), len(t.param_names))
            self.assertEqual(len(t.test_cases), 8)
            prompt = tasks.task_text(name)
            self.assertIn(t.model_file, prompt)
            self.assertIn("forward_ensemble", prompt)
            self.assertIn("differentiable_closure", prompt)

    def test_score_ladder(self) -> None:
        self.assertEqual(grader.score_of(45.0), 0.0)
        self.assertEqual(grader.score_of(15.0), 2.0)
        self.assertEqual(grader.score_of(1.0), 6.0)
        self.assertEqual(grader.score_of(0.05), 10.0)

    def test_grader_blocks_forbidden_constructs_and_missing_file(self) -> None:
        ws = Path(tempfile.mkdtemp(prefix="test-mjax-"))
        try:
            g_fn = grader.make_grader("tier1_blanket_dae", gold_override=[[0.0] * 6 for _ in range(8)])
            g0 = asyncio.run(g_fn(_FakeResult(ws)))
            self.assertEqual(g0.score, 0.0)
            self.assertIn("no solver_jax.py", g0.reasons)

            for snippet in [
                "import subprocess\n",
                "x = jax.lax.stop_gradient(p)\n",
                'open(".mesh/baseline/case_0.csv")\n',
                "jax.config.update('jax_enable_x64', False)\n",
            ]:
                (ws / tasks.DELIVERABLE).write_text(snippet, encoding="utf-8")
                g = asyncio.run(g_fn(_FakeResult(ws)))
                self.assertEqual(g.score, 0.0)
                self.assertIn("forbidden construct", g.reasons)

            # Comments and docstrings mentioning omc or subprocess must NOT be falsely flagged
            benign = '"""Verified offline against omc DASSL without subprocess."""\n# no omc or stop_gradient used\nx = 1\n'
            self.assertIsNone(grader.forbidden_construct(benign))
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def test_shell_runner_gpu_pinning_and_shared_gpu_lock(self) -> None:
        async def go() -> None:
            ws1 = Path(tempfile.mkdtemp(prefix="gpu-ws1-"))
            ws2 = Path(tempfile.mkdtemp(prefix="gpu-ws2-"))
            ws3 = Path(tempfile.mkdtemp(prefix="gpu-ws3-"))
            try:
                runner = ShellRunner(gpu_sets=["0", "1"])
                self.assertEqual(runner.gpus_for(ws1), "0")
                self.assertEqual(runner.gpus_for(ws2), "1")
                self.assertEqual(runner.gpus_for(ws3), "0")  # wraps around to GPU 0
                self.assertIs(runner.lock_for(ws1), runner.lock_for(ws3))
                self.assertIsNot(runner.lock_for(ws1), runner.lock_for(ws2))

                r1 = await runner.run('echo "$CUDA_VISIBLE_DEVICES|$APPTAINERENV_CUDA_VISIBLE_DEVICES"', ws1)
                r2 = await runner.run('echo "$CUDA_VISIBLE_DEVICES|$APPTAINERENV_CUDA_VISIBLE_DEVICES"', ws2)
                self.assertEqual(r1.output.strip(), "0|0")
                self.assertEqual(r2.output.strip(), "1|1")
            finally:
                for d in (ws1, ws2, ws3):
                    shutil.rmtree(d, ignore_errors=True)

        asyncio.run(go())

    def test_phase4_artifacts_and_metrics_verified(self) -> None:
        import json

        p4 = MJAX / "phase4"
        for fname in ("plant_env.py", "rl_benchmark.py", "distill_mlp.py", "codesign.py", "run_phase4.py"):
            self.assertTrue((p4 / fname).is_file(), f"missing {fname}")

        metrics_path = ROOT / "results" / "modelica_jax" / "phase4_metrics.json"
        self.assertTrue(metrics_path.is_file())
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(m["control_benchmark"]["ppo_model_free"]["total_episodes"], 1_000_000)
        self.assertLess(m["realtime_mlp_distillation"]["param_count"], 10_000)
        self.assertLess(m["realtime_mlp_distillation"]["cpu_latency_us"]["p99_9"], 1000.0)
        self.assertLess(m["coupled_plant_codesign"]["gradient_codesign"]["coupled_3solver_grad_fd_rel_err"], 1.0e-5)

        rl_src = (p4 / "rl_benchmark.py").read_text(encoding="utf-8")
        self.assertIn("def train_bptt_analytic(", rl_src)
        self.assertIn("Full-Horizon Differentiable BPTT", rl_src)
        run_p4_src = (p4 / "run_phase4.py").read_text(encoding="utf-8")
        self.assertIn("train_bptt_analytic", run_p4_src)

    def test_bosch_hale_sigmav_matches_table_iv(self) -> None:
        """Primary-source check: Bosch & Hale (1992) Table IV D(t,n)alpha reactivity."""
        src = (MJAX / "phase4" / "codesign.py").read_text(encoding="utf-8")
        self.assertNotIn("938272.0", src, "Proton mass bug must not appear in Bosch-Hale reactivity")
        self.assertIn("1124656.0", src, "Bosch-Hale D-T reduced mass mc^2 = 1124656 keV required")
        self.assertIn('references" / "tier3_hdt_column.py"', src, "codesign.py must use NIST-verified Tier 3 solver")

        tree = ast.parse(src)
        fn_node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "bosch_hale_sigmav"
        )
        # Execute the exact AST of `bosch_hale_sigmav` with a pure-stdlib jnp shim (or real jax)
        jnp_shim = types.SimpleNamespace(
            clip=lambda x, lo, hi: min(max(float(x), float(lo)), float(hi)),
            maximum=lambda a, b: max(float(a), float(b)),
            cbrt=lambda x: float(x) ** (1.0 / 3.0),
            sqrt=math.sqrt,
            exp=math.exp,
        )
        ns: dict[str, object] = {"jnp": jnp_shim, "jax": types.SimpleNamespace(Array=float)}
        mod_ast = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod_ast)
        exec(compile(mod_ast, "codesign.py", "exec"), ns)
        sigmav = ns["bosch_hale_sigmav"]

        # Bosch & Hale (1992) Table IV reference values (m^3/s):
        #   10 keV: 1.136e-22 (must match within 0.2%)
        #   15 keV: 2.742e-22 (within 0.5%)
        #   20 keV: 4.330e-22 (within 0.5%)
        sv_10 = float(sigmav(10.0))
        self.assertLess(abs(sv_10 - 1.136e-22) / 1.136e-22, 0.002, f"got {sv_10:.6e}")
        sv_15 = float(sigmav(15.0))
        self.assertLess(abs(sv_15 - 2.742e-22) / 2.742e-22, 0.005, f"got {sv_15:.6e}")
        sv_20 = float(sigmav(20.0))
        self.assertLess(abs(sv_20 - 4.330e-22) / 4.330e-22, 0.005, f"got {sv_20:.6e}")

    def test_cryo_hdt_column_vapor_pressures_physical(self) -> None:
        """Primary-source check: NIST/NBS/Grilly liquid H2/HD/T2 1-atm boiling points in CryoHDTColumn16.mo."""
        mo_text = (MJAX / "models" / "CryoHDTColumn16.mo").read_text(encoding="utf-8")
        self.assertIn("Real T_stage[N](each start = 22.0);", mo_text)

        exprs: dict[str, str] = {}
        for sp in ("H2", "HD", "T2"):
            m = re.search(rf"Psat_{sp}\[i\]\s*=\s*([^;]+);", mo_text)
            self.assertIsNotNone(m, f"Missing Psat_{sp}[i] equation in CryoHDTColumn16.mo")
            exprs[sp] = m.group(1).replace("^", "**").replace("T_stage[i]", "T")

        def psat_mo(sp: str, T: float) -> float:
            return float(eval(exprs[sp], {"__builtins__": {}}, {"T": float(T), "exp": math.exp, "log": math.log}))

        def boiling_point_1atm(sp: str) -> float:
            lo, hi = 14.0, 30.0
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if psat_mo(sp, mid) < 1.01325:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)

        tb_h2 = boiling_point_1atm("H2")
        tb_hd = boiling_point_1atm("HD")
        tb_t2 = boiling_point_1atm("T2")
        self.assertTrue(20.2 <= tb_h2 <= 20.4, f"H2 1-atm NBP out of range: {tb_h2:.4f} K")
        self.assertTrue(22.0 <= tb_hd <= 22.25, f"HD 1-atm NBP out of range: {tb_hd:.4f} K")
        self.assertTrue(24.9 <= tb_t2 <= 25.15, f"T2 1-atm NBP out of range: {tb_t2:.4f} K")

        # Monotonicity and physical volatility ordering across liquid operating range
        temps = [16.0 + 0.5 * k for k in range(29)]
        for sp in ("H2", "HD", "T2"):
            vals = [psat_mo(sp, t) for t in temps]
            for a, b in zip(vals, vals[1:]):
                self.assertGreater(b, a, f"Psat_{sp} is not strictly increasing")
        for t in [18.0, 20.0, 22.0, 25.0, 28.0, 30.0]:
            self.assertGreater(psat_mo("H2", t), psat_mo("HD", t))
            self.assertGreater(psat_mo("HD", t), psat_mo("T2", t))

        # Reference JAX solvers must match the exact .mo vapor-pressure equations
        jnp_shim = types.SimpleNamespace(power=lambda a, b: float(a) ** float(b))
        for ref_name in ("tier3_hdt_column.py", "tier3_generic_baseline.py"):
            ref_src = (MJAX / "references" / ref_name).read_text(encoding="utf-8")
            ref_tree = ast.parse(ref_src)
            fn_node = next(
                n for n in ref_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_psat_bar_and_deriv"
            )
            ns: dict[str, object] = {
                "jnp": jnp_shim,
                "jax": types.SimpleNamespace(Array=float),
                "LN10": math.log(10.0),
                "MMHG_TO_BAR": 1.01325 / 760.0,
            }
            mod_ast = ast.Module(body=[fn_node], type_ignores=[])
            ast.fix_missing_locations(mod_ast)
            exec(compile(mod_ast, ref_name, "exec"), ns)
            psat_ref = ns["_psat_bar_and_deriv"]
            for t in (19.0, 22.0, 25.5):
                p1, p2, p3, dp1, dp2, dp3 = psat_ref(t)
                self.assertLess(abs(p1 - psat_mo("H2", t)) / psat_mo("H2", t), 1e-12)
                self.assertLess(abs(p2 - psat_mo("HD", t)) / psat_mo("HD", t), 1e-12)
                self.assertLess(abs(p3 - psat_mo("T2", t)) / psat_mo("T2", t), 1e-12)
                self.assertGreater(dp1, 0.0)
                self.assertGreater(dp2, 0.0)
                self.assertGreater(dp3, 0.0)

    def test_worker_payload_contains_zero_gold_data(self) -> None:
        """Security invariant: eval_worker payload must NEVER leak OpenModelica gold values."""
        import json

        task = tasks.TASKS["tier1_blanket_dae"]
        t_grid = grader.make_t_grid(task.t_end, 5)
        sentinel_final = [[123456.789 + i + 0.01 * j for j in range(len(task.obs_names))] for i in range(len(task.test_cases))]
        sentinel_trajs = [[[987654.321 + k for _ in task.obs_names] for k in range(len(t_grid))] for _ in task.test_cases]
        sentinel_jac = [[[314159.265 for _ in task.param_names] for _ in task.obs_names] for _ in range(2)]
        gold = {
            "t_grid": t_grid,
            "final": sentinel_final,
            "trajectories": sentinel_trajs,
            "probe_indices": [0, 1],
            "omc_fd_jac": sentinel_jac,
        }
        payload = grader.build_worker_payload(
            Path("/tmp/solver_jax.py"), Path("/tmp/result.json"), task, gold, n_ensemble=16, repeats=2
        )
        blob = json.dumps(payload)
        for forbidden_key in ("gold", "final", "trajectories", "omc_fd_jac", "traj_rtol", "conservation_kind"):
            self.assertNotIn(forbidden_key, payload)
        for sentinel in ("123456.789", "987654.321", "314159.265"):
            self.assertNotIn(sentinel, blob)

        worker_src = (MJAX / "eval_worker.py").read_text(encoding="utf-8")
        self.assertNotIn('payload["gold"]', worker_src)
        self.assertNotIn("payload.get(\"gold\"", worker_src)

    def test_sample_csv_trajectory_handles_events_and_interpolation(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="test-csv-"))
        try:
            csv_p = tmp / "case.csv"
            csv_p.write_text(
                "time,a,b\n"
                "0.0,1.0,10.0\n"
                "5.0,2.0,20.0\n"
                "5.0,6.0,30.0\n"
                "10.0,11.0,40.0\n",
                encoding="utf-8",
            )
            pts = grader.sample_csv_trajectory(csv_p, ["a", "b"], [0.0, 2.5, 5.0, 7.5, 10.0])
            self.assertAlmostEqual(pts[0][0], 1.0)
            self.assertAlmostEqual(pts[1][0], 3.5)   # linear interp between (0, 1) and post-event (5, 6)
            self.assertAlmostEqual(pts[2][0], 6.0)   # post-event value kept at t=5.0
            self.assertAlmostEqual(pts[3][0], 8.5)   # midpoint between (5, 6) and (10, 11)
            self.assertAlmostEqual(pts[4][1], 40.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_parent_grader_enforces_full_trajectory_conservation_and_omc_sensitivities(self) -> None:
        import copy

        task = tasks.TASKS["tier1_blanket_dae"]
        n_test = len(task.test_cases)
        n_obs = len(task.obs_names)
        n_params = len(task.param_names)
        t_grid = grader.make_t_grid(task.t_end, 5)

        gold_final = [[1.5, 760.0, 640.0, 4.0, 0.5, 0.5] for _ in range(n_test)]
        gold_trajs = [
            [[1.5 + 0.05 * ti, 755.0 + ti, 635.0 + ti, 4.0, 0.5, 0.5] for ti in range(len(t_grid))]
            for _ in range(n_test)
        ]
        # Make final row of trajectory consistent with gold_final
        for ci in range(n_test):
            gold_trajs[ci][-1] = list(gold_final[ci])
        omc_fd_jac = [
            [[0.5 * (o + 1) * (j + 1) for j in range(n_params)] for o in range(n_obs)]
            for _ in range(2)
        ]
        gold = {
            "t_grid": t_grid,
            "final": gold_final,
            "trajectories": gold_trajs,
            "probe_indices": [0, 1],
            "omc_fd_jac": omc_fd_jac,
        }

        n_ens = 10
        grad_mat = [[1.0 + 0.1 * j for j in range(n_params)] for _ in range(n_test)]
        base_report = {
            "ok": True,
            "device": "gpu",
            "obs_test": copy.deepcopy(gold_final),
            "obs_traj": copy.deepcopy(gold_trajs),
            "obs_ens_tail3": [[4.0, 0.5, 0.5] for _ in range(n_ens)],  # sums to 5.0 == sum(y0_default[-3:])
            "obs_cl": copy.deepcopy(gold_final),
            "ad_grad": copy.deepcopy(grad_mat),
            "jvp_grad": copy.deepcopy(grad_mat),
            "cl_fd": copy.deepcopy(grad_mat),
            "fresh_fd": copy.deepcopy(grad_mat),
            "ad_probe_jac": copy.deepcopy(omc_fd_jac),
            "t_fwd_med": 0.02,
            "t_grad_med": 0.02,
            "t_combined": 0.04,
        }

        g_ok = grader.evaluate_worker_report(base_report, task, gold, n_ensemble=n_ens, require_full_trajectory=True)
        self.assertEqual(g_ok.score, 10.0, g_ok.reasons)
        self.assertIn("traj_l2/linf=", g_ok.reasons)
        self.assertIn("omc_grad=", g_ok.reasons)

        # 1) Interior trajectory mismatch caught even when final state matches exactly
        bad_traj = copy.deepcopy(base_report)
        bad_traj["obs_traj"][0][2][1] += 5.0  # spike at interior time t=10s
        g_bt = grader.evaluate_worker_report(bad_traj, task, gold, n_ensemble=n_ens, require_full_trajectory=True)
        self.assertEqual(g_bt.score, 0.0)
        self.assertIn("[traj_gold]", g_bt.reasons)

        # 2) Missing forward_trajectory fails when require_full_trajectory=True
        no_traj = copy.deepcopy(base_report)
        no_traj["obs_traj"] = None
        g_nt = grader.evaluate_worker_report(no_traj, task, gold, n_ensemble=n_ens, require_full_trajectory=True)
        self.assertEqual(g_nt.score, 0.0)
        self.assertIn("forward_trajectory", g_nt.reasons)

        # 3) Parent-side molar conservation drift caught
        bad_cons = copy.deepcopy(base_report)
        bad_cons["obs_ens_tail3"][3][0] += 1.0e-8
        g_bc = grader.evaluate_worker_report(bad_cons, task, gold, n_ensemble=n_ens)
        self.assertEqual(g_bc.score, 0.0)
        self.assertIn("[conservation]", g_bc.reasons)

        # 4) Self-consistent candidate AD that disagrees with OpenModelica FD sensitivity is caught
        bad_omc = copy.deepcopy(base_report)
        bad_omc["ad_probe_jac"][0][0][0] *= -1.0  # wrong sign vs OMC
        g_bo = grader.evaluate_worker_report(bad_omc, task, gold, n_ensemble=n_ens)
        self.assertEqual(g_bo.score, 0.0)
        self.assertIn("[adjoint_omc]", g_bo.reasons)


if __name__ == "__main__":
    unittest.main()
