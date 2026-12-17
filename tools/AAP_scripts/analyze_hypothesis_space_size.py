# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Quantify non-pruned hypothesis space size across Main, Offspring, and Offspring+AAP.

Compares three experimental conditions across the core single-LM YCB benchmarks
(10-object distinct, 10-object similar, and 77-object, clean and noisy):

1. ``main``: no offspring hypotheses, no AAPs
   (``no_absent_attended_percept/<bench>`` with ``sample_offspring_on_goal=false``).
2. ``offspring``: offspring hypotheses only, no AAPs
   (``no_absent_attended_percept/<bench>``).
3. ``offspring_aap``: offspring hypotheses + AAPs (``<bench>``).

For every episode, hooks ``lm.matching_step`` to measure non-pruned hypothesis
counts for (a) the **MLH object** and (b) **all objects** combined, recording:
- Full-episode mean, median, peak, final, and cumulative hypothesis-steps.
- Post-step-10 mean (after initial burst/slope-pruning, when goals/offspring/AAP
  operate) and post-first-goal mean.
- Per-step trajectory averages (steps 1..80) for plotting.
- Paired statistical comparisons (Wilcoxon signed-rank, % changes, CIs).

Usage::

    .venv/bin/python \
        tools/AAP_scripts/analyze_hypothesis_space_size.py \
        --workers 12
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import hydra
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from tbp.monty.frameworks.run_env import setup_env

setup_env()

from tbp.monty.frameworks.environments.object_init_samplers import (  # noqa: E402
    Predefined,
)
from tbp.monty.frameworks.experiments.mode import ExperimentMode  # noqa: E402
from tbp.monty.frameworks.run_parallel import (  # noqa: E402
    generate_parallel_eval_configs,
)
from tbp.monty.hydra import instantiate_experiment  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
CONF_DIR = str((REPO_ROOT / "src" / "tbp" / "monty" / "conf").resolve())
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT.parent
    / "results"
    / "AAP_analysis"
    / "script_outputs"
    / "hypothesis_space_size"
)

# All 15 core single-LM YCB benchmarks (11 YCB-10 + 4 YCB-77)
CORE_YCB_BENCHMARKS: list[tuple[str, str, str]] = [
    # (exp_name, suite, short_label)
    ("base_config_10distinctobj_dist_agent", "YCB-10 Distinct", "base_10dist_dist"),
    ("base_config_10distinctobj_surf_agent", "YCB-10 Distinct", "base_10dist_surf"),
    ("randrot_10distinctobj_surf_agent", "YCB-10 Distinct", "rr_10dist_surf"),
    (
        "randrot_noise_10distinctobj_dist_agent",
        "YCB-10 Distinct",
        "rr_noise_10dist_dist",
    ),
    (
        "randrot_noise_10distinctobj_surf_agent",
        "YCB-10 Distinct",
        "rr_noise_10dist_surf",
    ),
    (
        "randomrot_rawnoise_10distinctobj_surf_agent",
        "YCB-10 Distinct",
        "rr_rawnoise_10dist_surf",
    ),
    (
        "randrot_noise_10distinctobj_dist_on_distm",
        "YCB-10 Distinct",
        "rr_noise_10dist_d2d",
    ),
    (
        "randrot_noise_10distinctobj_vocus_on_vocusm",
        "YCB-10 Distinct",
        "rr_noise_10dist_v2v",
    ),
    ("base_10simobj_surf_agent", "YCB-10 Similar", "base_10sim_surf"),
    ("randrot_noise_10simobj_dist_agent", "YCB-10 Similar", "rr_noise_10sim_dist"),
    ("randrot_noise_10simobj_surf_agent", "YCB-10 Similar", "rr_noise_10sim_surf"),
    ("base_77obj_dist_agent", "YCB-77", "base_77obj_dist"),
    ("base_77obj_surf_agent", "YCB-77", "base_77obj_surf"),
    ("randrot_noise_77obj_dist_agent", "YCB-77", "rr_noise_77obj_dist"),
    ("randrot_noise_77obj_surf_agent", "YCB-77", "rr_noise_77obj_surf"),
]

CONDITIONS: list[str] = ["main", "offspring", "offspring_aap"]
COND_LABELS: dict[str, str] = {
    "main": "Main (No Offspring, No AAP)",
    "offspring": "Offspring Only",
    "offspring_aap": "Offspring + AAP",
}
COND_COLORS: dict[str, str] = {
    "main": "#64748B",  # slate gray
    "offspring": "#2563EB",  # blue
    "offspring_aap": "#DB2777",  # pink/magenta
}
TRAJ_MAX_STEPS = 80


# ---------------------------------------------------------------------------
# Worker: run a shard of episodes reusing one instantiated MontyExperiment
# ---------------------------------------------------------------------------


def _condition_overrides(bench: str, condition: str) -> list[str]:
    """Return Hydra override list for ``(bench, condition)``.

    Returns:
        List of Hydra override strings.

    Raises:
        ValueError: If ``condition`` is not recognized.
    """
    if condition == "main":
        return [
            f"experiment=no_absent_attended_percept/{bench}",
            "logging=basic_warning_monty_runs",
            "experiment.config.monty_config.learning_modules."
            "learning_module_0.sample_offspring_on_goal=false",
        ]
    if condition == "offspring":
        return [
            f"experiment=no_absent_attended_percept/{bench}",
            "logging=basic_warning_monty_runs",
        ]
    if condition == "offspring_aap":
        return [
            f"experiment={bench}",
            "logging=basic_warning_monty_runs",
        ]
    raise ValueError(f"Unknown condition: {condition}")


def _extract_episode_spec(ep_cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract picklable episode spec from one parallel eval config.

    Returns:
        Dictionary with episode index, object name, and pose/scale tuples.
    """
    iface_args = ep_cfg["config"]["eval_env_interface_args"]
    obj_name = iface_args["object_names"][0]
    sampler = iface_args["object_init_sampler"]
    return {
        "ep_idx": int(ep_cfg["config"]["episode"]),
        "object_name": str(obj_name),
        "positions": [tuple(float(v) for v in p) for p in sampler.positions],
        "rotations": [tuple(float(v) for v in r) for r in sampler.rotations],
        "scales": [tuple(float(v) for v in s) for s in sampler.scales],
    }


def _run_shard_worker(
    args: tuple[str, str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    """Run a shard of episodes in one worker, reusing the MuJoCo experiment.

    Returns:
        Tuple of ``(episode_rows, trajectory_accumulators)``.
    """
    bench, condition, ep_specs = args
    logging.disable(logging.WARNING)
    setup_env()

    with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = hydra.compose(
            config_name="experiment",
            overrides=_condition_overrides(bench, condition),
        )

    scratch = Path(tempfile.mkdtemp(prefix=f"hs_{bench}_{condition}_"))
    cfg.experiment.config.logging.output_dir = str(scratch)
    cfg.experiment.config.do_train = False
    cfg.experiment.config.do_eval = True
    cfg.experiment.config.n_eval_epochs = 1

    episode_rows: list[dict[str, Any]] = []
    # Trajectory sums & counts for steps 1..TRAJ_MAX_STEPS
    traj_sum_mlh = np.zeros(TRAJ_MAX_STEPS, dtype=np.float64)
    traj_sum_all = np.zeros(TRAJ_MAX_STEPS, dtype=np.float64)
    traj_cnt = np.zeros(TRAJ_MAX_STEPS, dtype=np.int64)

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            with instantiate_experiment(cfg.experiment) as exp:
                exp.save_state_dir = lambda output_dir=None: None  # noqa: ARG005
                exp.experiment_mode = ExperimentMode.EVAL
                exp.logger_handler.pre_eval(exp.logger_args)
                exp.model.set_experiment_mode(ExperimentMode.EVAL)
                exp.env_interface = exp.eval_env_interface
                lm = exp.model.learning_modules[0]
                orig_match = lm.matching_step

                step_state: dict[str, Any] = {}

                def reset_step_state() -> None:
                    step_state.clear()
                    step_state.update(
                        {
                            "mlh_counts": [],
                            "all_counts": [],
                            "target_counts": [],
                            "poss_mlh_counts": [],
                            "poss_all_counts": [],
                            "goal_steps": [],
                            "n_aaps": 0,
                            "total_offspring": 0,
                            "total_aap_culled": 0,
                            "total_aap_penalized": 0,
                            "target_obj": None,
                        }
                    )

                def wrapped_match(ctx, percepts):
                    is_aap = any(p.is_absent_attended_percept() for p in percepts)
                    is_loc_only = (not is_aap) and all(
                        not p.process_features_in_lm for p in percepts if p.is_from_sm()
                    )
                    res = orig_match(ctx, percepts)

                    if not is_loc_only:
                        n_all = sum(int(h.count) for h in lm._hypotheses.values())
                        cur_mlh = lm.current_mlh or {}
                        mlh_g = cur_mlh.get("graph_id")
                        if mlh_g in lm._hypotheses:
                            n_mlh = int(lm._hypotheses[mlh_g].count)
                        else:
                            n_mlh = 0

                        tgt_g = step_state["target_obj"]
                        if tgt_g in lm._hypotheses:
                            n_tgt = int(lm._hypotheses[tgt_g].count)
                        else:
                            n_tgt = 0

                        n_poss_all = 0
                        n_poss_mlh = 0
                        for g_id, h_space in lm._hypotheses.items():
                            if h_space.count > 0:
                                p_cnt = int(len(lm.get_possible_hypothesis_ids(g_id)))
                                n_poss_all += p_cnt
                                if g_id == mlh_g:
                                    n_poss_mlh = p_cnt

                        step_state["mlh_counts"].append(n_mlh)
                        step_state["all_counts"].append(n_all)
                        step_state["target_counts"].append(n_tgt)
                        step_state["poss_mlh_counts"].append(n_poss_mlh)
                        step_state["poss_all_counts"].append(n_poss_all)

                        emitted_goal = bool(
                            lm.gsg is not None and lm.gsg.output_goals()
                        )
                        if emitted_goal:
                            step_state["goal_steps"].append(
                                len(step_state["mlh_counts"])
                            )
                            if mlh_g in lm.hypotheses_updater_telemetry:
                                tel = lm.hypotheses_updater_telemetry[mlh_g] or {}
                                off_ids = tel.get("offspring_added_ids")
                                if off_ids is not None:
                                    step_state["total_offspring"] += int(len(off_ids))

                        if is_aap:
                            step_state["n_aaps"] += 1
                            for tel in lm.hypotheses_updater_telemetry.values():
                                if not tel:
                                    continue
                                c_ids = tel.get("absent_attended_percept_removed_ids")
                                p_ids = tel.get("absent_attended_percept_penalized_ids")
                                if c_ids is not None:
                                    step_state["total_aap_culled"] += int(len(c_ids))
                                if p_ids is not None:
                                    step_state["total_aap_penalized"] += int(len(p_ids))

                    return res

                lm.matching_step = wrapped_match

                for spec in ep_specs:
                    ep_idx = spec["ep_idx"]
                    obj = spec["object_name"]
                    sampler = Predefined(
                        positions=spec["positions"],
                        rotations=spec["rotations"],
                        scales=spec["scales"],
                    )
                    exp.eval_epochs = 0
                    exp.eval_episodes = ep_idx
                    iface = exp.eval_env_interface
                    iface.object_names = [obj]
                    iface.n_objects = 1
                    iface.object_init_sampler = sampler
                    iface.epochs = 0
                    iface.episodes = 0
                    iface.object_params = sampler(
                        iface.seed, iface.experiment_mode, 0, 0
                    )
                    iface.change_object_by_idx(0)

                    reset_step_state()
                    step_state["target_obj"] = obj

                    t0 = time.perf_counter()
                    exp.try_run_episode()
                    elapsed = time.perf_counter() - t0

                    mlh_arr = np.asarray(step_state["mlh_counts"], dtype=np.float64)
                    all_arr = np.asarray(step_state["all_counts"], dtype=np.float64)
                    tgt_arr = np.asarray(step_state["target_counts"], dtype=np.float64)
                    p_mlh_arr = np.asarray(
                        step_state["poss_mlh_counts"], dtype=np.float64
                    )
                    p_all_arr = np.asarray(
                        step_state["poss_all_counts"], dtype=np.float64
                    )
                    n_steps = int(len(mlh_arr))

                    # Update per-step trajectory accumulators
                    k = min(n_steps, TRAJ_MAX_STEPS)
                    if k > 0:
                        traj_sum_mlh[:k] += mlh_arr[:k]
                        traj_sum_all[:k] += all_arr[:k]
                        traj_cnt[:k] += 1

                    # Post-step-10 (steps 10..T, 1-indexed -> slice [9:])
                    post10_mlh = float(np.mean(mlh_arr[9:])) if n_steps >= 10 else None
                    post10_all = float(np.mean(all_arr[9:])) if n_steps >= 10 else None

                    # Post-first-goal slice
                    first_goal = (
                        step_state["goal_steps"][0]
                        if step_state["goal_steps"]
                        else None
                    )
                    if first_goal is not None and first_goal <= n_steps:
                        post_goal_mlh = float(np.mean(mlh_arr[first_goal - 1 :]))
                        post_goal_all = float(np.mean(all_arr[first_goal - 1 :]))
                    else:
                        post_goal_mlh = None
                        post_goal_all = None

                    # Step-1 vs step-2+ (excluding initial burst)
                    post1_mlh = float(np.mean(mlh_arr[1:])) if n_steps >= 2 else None
                    post1_all = float(np.mean(all_arr[1:])) if n_steps >= 2 else None

                    cur_mlh = lm.current_mlh or {}
                    detected_obj = cur_mlh.get("graph_id")
                    correct = bool(detected_obj == obj)

                    episode_rows.append(
                        {
                            "benchmark": bench,
                            "condition": condition,
                            "ep_idx": ep_idx,
                            "object": obj,
                            "n_matching_steps": n_steps,
                            "mean_mlh": float(np.mean(mlh_arr)) if n_steps else 0.0,
                            "median_mlh": float(np.median(mlh_arr)) if n_steps else 0.0,
                            "max_mlh": float(np.max(mlh_arr)) if n_steps else 0.0,
                            "final_mlh": float(mlh_arr[-1]) if n_steps else 0.0,
                            "cum_mlh": float(np.sum(mlh_arr)) if n_steps else 0.0,
                            "post1_mean_mlh": post1_mlh,
                            "post10_mean_mlh": post10_mlh,
                            "post_goal_mean_mlh": post_goal_mlh,
                            "mean_all": float(np.mean(all_arr)) if n_steps else 0.0,
                            "median_all": float(np.median(all_arr)) if n_steps else 0.0,
                            "max_all": float(np.max(all_arr)) if n_steps else 0.0,
                            "final_all": float(all_arr[-1]) if n_steps else 0.0,
                            "cum_all": float(np.sum(all_arr)) if n_steps else 0.0,
                            "post1_mean_all": post1_all,
                            "post10_mean_all": post10_all,
                            "post_goal_mean_all": post_goal_all,
                            "mean_target": float(np.mean(tgt_arr)) if n_steps else 0.0,
                            "mean_poss_mlh": (
                                float(np.mean(p_mlh_arr)) if n_steps else 0.0
                            ),
                            "mean_poss_all": (
                                float(np.mean(p_all_arr)) if n_steps else 0.0
                            ),
                            "n_goals": len(step_state["goal_steps"]),
                            "n_aaps": step_state["n_aaps"],
                            "total_offspring": step_state["total_offspring"],
                            "total_aap_culled": step_state["total_aap_culled"],
                            "total_aap_penalized": step_state["total_aap_penalized"],
                            "correct": correct,
                            "terminal_state": str(lm.terminal_state),
                            "wall_time_s": round(elapsed, 4),
                        }
                    )
    finally:
        for p in sorted(scratch.rglob("*"), reverse=True):
            if p.is_file():
                p.unlink(missing_ok=True)
            elif p.is_dir():
                p.rmdir()
        if scratch.exists():
            scratch.rmdir()

    traj = {
        "sum_mlh": traj_sum_mlh.tolist(),
        "sum_all": traj_sum_all.tolist(),
        "cnt": traj_cnt.tolist(),
    }
    return episode_rows, traj


def run_benchmark_condition(
    bench: str,
    condition: str,
    cache_dir: Path,
    *,
    workers: int,
    max_episodes: int | None = None,
    force_rerun: bool = False,
) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    """Run (or load cached) episodes for one ``(bench, condition)`` pair.

    Returns:
        Tuple of ``(episodes_df, trajectory_dict)``.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / f"{bench}__{condition}.csv"
    traj_path = cache_dir / f"{bench}__{condition}__traj.json"
    if csv_path.exists() and traj_path.exists() and not force_rerun:
        return pd.read_csv(csv_path), json.loads(traj_path.read_text())

    with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = hydra.compose(
            config_name="experiment",
            overrides=_condition_overrides(bench, condition),
        )
    ep_cfgs = generate_parallel_eval_configs(
        cfg.experiment, cfg.experiment.config.logging.run_name
    )
    if max_episodes is not None:
        ep_cfgs = ep_cfgs[:max_episodes]
    specs = [_extract_episode_spec(c) for c in ep_cfgs]

    n_workers = min(workers, len(specs))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
    for i, sp in enumerate(specs):
        shards[i % n_workers].append(sp)

    work_items = [(bench, condition, sh) for sh in shards if sh]
    t0 = time.perf_counter()
    if len(work_items) == 1:
        results = [_run_shard_worker(work_items[0])]
    else:
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"hs_ipc_{bench}_{condition}_"))
        procs: list[tuple[subprocess.Popen[str], Path]] = []
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        try:
            for wi, (w_bench, w_cond, w_specs) in enumerate(work_items):
                in_file = tmp_dir / f"in_{wi}.json"
                out_file = tmp_dir / f"out_{wi}.json"
                in_file.write_text(
                    json.dumps(
                        {
                            "bench": w_bench,
                            "condition": w_cond,
                            "specs": w_specs,
                            "out_file": str(out_file),
                        }
                    )
                )
                proc = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--worker-spec", str(in_file)],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                procs.append((proc, out_file))

            results = []
            for wi, (proc, out_file) in enumerate(procs):
                _, stderr_txt = proc.communicate()
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Worker {wi} failed (rc={proc.returncode}):\n{stderr_txt}"
                    )
                payload = json.loads(out_file.read_text())
                results.append((payload["rows"], payload["traj"]))
        finally:
            for p in sorted(tmp_dir.rglob("*"), reverse=True):
                if p.is_file():
                    p.unlink(missing_ok=True)
                elif p.is_dir():
                    p.rmdir()
            if tmp_dir.exists():
                tmp_dir.rmdir()
    wall = time.perf_counter() - t0

    all_rows: list[dict[str, Any]] = []
    sum_mlh = np.zeros(TRAJ_MAX_STEPS, dtype=np.float64)
    sum_all = np.zeros(TRAJ_MAX_STEPS, dtype=np.float64)
    cnt = np.zeros(TRAJ_MAX_STEPS, dtype=np.int64)
    for rows, traj in results:
        all_rows.extend(rows)
        sum_mlh += np.asarray(traj["sum_mlh"], dtype=np.float64)
        sum_all += np.asarray(traj["sum_all"], dtype=np.float64)
        cnt += np.asarray(traj["cnt"], dtype=np.int64)

    df = pd.DataFrame(all_rows).sort_values("ep_idx").reset_index(drop=True)
    df.to_csv(csv_path, index=False)
    traj_out = {
        "sum_mlh": sum_mlh.tolist(),
        "sum_all": sum_all.tolist(),
        "cnt": cnt.tolist(),
    }
    traj_path.write_text(json.dumps(traj_out))
    print(
        f"  [{bench}] {condition:13s}: {len(df):3d} eps in {wall:5.1f}s | "
        f"mean_mlh={df['mean_mlh'].mean():7.1f}  mean_all={df['mean_all'].mean():8.1f}  "
        f"post10_mlh={df['post10_mean_mlh'].mean():6.1f}  "
        f"steps={df['n_matching_steps'].mean():5.1f}",
        flush=True,
    )
    return df, traj_out


# ---------------------------------------------------------------------------
# Statistical summaries & plotting
# ---------------------------------------------------------------------------


def _paired_comparison(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    col: str,
) -> dict[str, float]:
    """Compute paired summary stats for ``df_b[col] - df_a[col]``.

    Returns:
        Dictionary of paired counts, means, medians, % deltas, and Wilcoxon p.
    """
    merged = df_a[["benchmark", "ep_idx", col]].merge(
        df_b[["benchmark", "ep_idx", col]],
        on=["benchmark", "ep_idx"],
        suffixes=("_a", "_b"),
    )
    merged = merged.dropna(subset=[f"{col}_a", f"{col}_b"])
    a = merged[f"{col}_a"].to_numpy(dtype=np.float64)
    b = merged[f"{col}_b"].to_numpy(dtype=np.float64)
    diff = b - a
    n = len(diff)
    if n == 0:
        return {
            "n": 0,
            "mean_a": np.nan,
            "mean_b": np.nan,
            "median_a": np.nan,
            "median_b": np.nan,
            "mean_diff": np.nan,
            "median_diff": np.nan,
            "pct_change_mean": np.nan,
            "pct_change_median": np.nan,
            "wilcoxon_p": np.nan,
        }
    nonzero = diff[diff != 0]
    if len(nonzero) >= 1:
        p_val = float(wilcoxon(nonzero, alternative="two-sided").pvalue)
    else:
        p_val = 1.0
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    med_a = float(np.median(a))
    med_b = float(np.median(b))
    return {
        "n": int(n),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "median_a": med_a,
        "median_b": med_b,
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "pct_change_mean": (
            100.0 * (mean_b - mean_a) / mean_a if mean_a != 0 else np.nan
        ),
        "pct_change_median": (
            100.0 * (med_b - med_a) / med_a if med_a != 0 else np.nan
        ),
        "wilcoxon_p": p_val,
    }


def _fmt_p(p: float) -> str:
    """Format a p-value concisely."""
    if np.isnan(p):
        return "n/a"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def build_summary_tables(
    all_df: pd.DataFrame,
    bench_meta: list[tuple[str, str, str]],
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-benchmark and suite-level paired comparison tables.

    Returns:
        Tuple of ``(suite_summary_df, bench_summary_df)``.
    """
    suite_map = {b: s for b, s, _ in bench_meta}
    short_map = {b: sh for b, _, sh in bench_meta}
    all_df = all_df.copy()
    all_df["suite"] = all_df["benchmark"].map(suite_map)
    all_df["short"] = all_df["benchmark"].map(short_map)

    metrics = [
        ("mean_mlh", "MLH Obj: Episode Mean"),
        ("post10_mean_mlh", "MLH Obj: Post-Step-10 Mean"),
        ("cum_mlh", "MLH Obj: Cumulative Hyp-Steps"),
        ("mean_all", "All Objs: Episode Mean"),
        ("post10_mean_all", "All Objs: Post-Step-10 Mean"),
        ("cum_all", "All Objs: Cumulative Hyp-Steps"),
        ("n_matching_steps", "Matching Steps"),
    ]
    pairs = [
        ("main", "offspring", "Offspring vs Main"),
        ("offspring", "offspring_aap", "AAP vs Offspring"),
        ("main", "offspring_aap", "AAP vs Main"),
    ]

    suite_groups = [
        ("All Core YCB", all_df),
        ("YCB-10 Distinct", all_df[all_df["suite"] == "YCB-10 Distinct"]),
        ("YCB-10 Similar", all_df[all_df["suite"] == "YCB-10 Similar"]),
        ("YCB-77", all_df[all_df["suite"] == "YCB-77"]),
    ]

    suite_rows: list[dict[str, Any]] = []
    for g_name, g_df in suite_groups:
        if g_df.empty:
            continue
        for col, m_label in metrics:
            for c_a, c_b, p_label in pairs:
                st = _paired_comparison(
                    g_df[g_df["condition"] == c_a],
                    g_df[g_df["condition"] == c_b],
                    col,
                )
                suite_rows.append(
                    {
                        "suite": g_name,
                        "metric": col,
                        "metric_label": m_label,
                        "comparison": p_label,
                        **st,
                    }
                )
    suite_df = pd.DataFrame(suite_rows)
    suite_df.to_csv(out_dir / "suite_hypothesis_space_summary.csv", index=False)

    bench_rows: list[dict[str, Any]] = []
    for b, suite, short in bench_meta:
        b_df = all_df[all_df["benchmark"] == b]
        if b_df.empty:
            continue
        row: dict[str, Any] = {"benchmark": b, "short": short, "suite": suite}
        for c in CONDITIONS:
            c_df = b_df[b_df["condition"] == c]
            row[f"n_{c}"] = len(c_df)
            for col in [
                "mean_mlh",
                "post10_mean_mlh",
                "cum_mlh",
                "mean_all",
                "post10_mean_all",
                "cum_all",
                "n_matching_steps",
            ]:
                row[f"{col}_{c}"] = float(c_df[col].mean())
        for col in [
            "mean_mlh",
            "post10_mean_mlh",
            "cum_mlh",
            "mean_all",
            "post10_mean_all",
            "cum_all",
        ]:
            st_om = _paired_comparison(
                b_df[b_df["condition"] == "main"],
                b_df[b_df["condition"] == "offspring"],
                col,
            )
            st_ao = _paired_comparison(
                b_df[b_df["condition"] == "offspring"],
                b_df[b_df["condition"] == "offspring_aap"],
                col,
            )
            st_am = _paired_comparison(
                b_df[b_df["condition"] == "main"],
                b_df[b_df["condition"] == "offspring_aap"],
                col,
            )
            row[f"{col}_pct_off_vs_main"] = st_om["pct_change_mean"]
            row[f"{col}_p_off_vs_main"] = st_om["wilcoxon_p"]
            row[f"{col}_pct_aap_vs_off"] = st_ao["pct_change_mean"]
            row[f"{col}_p_aap_vs_off"] = st_ao["wilcoxon_p"]
            row[f"{col}_pct_aap_vs_main"] = st_am["pct_change_mean"]
            row[f"{col}_p_aap_vs_main"] = st_am["wilcoxon_p"]
        bench_rows.append(row)
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(out_dir / "per_benchmark_hypothesis_space_summary.csv", index=False)
    return suite_df, bench_df


def plot_suite_comparison(
    all_df: pd.DataFrame,
    suite_df: pd.DataFrame,
    bench_meta: list[tuple[str, str, str]],
    out_path: Path,
) -> None:
    """Plot 2x3 suite-level comparison: MLH Object (top) vs All Objects (bottom)."""
    suite_map = {b: s for b, s, _ in bench_meta}
    df = all_df.copy()
    df["suite"] = df["benchmark"].map(suite_map)
    suites = [
        s for s in ["YCB-10 Distinct", "YCB-10 Similar", "YCB-77"]
        if s in df["suite"].unique()
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.2), gridspec_kw={"hspace": 0.34, "wspace": 0.25})
    panels = [
        (0, 0, "mean_mlh", "MLH Object: Full-Episode Mean\n(non-pruned hypotheses / step)"),
        (0, 1, "post10_mean_mlh", "MLH Object: Post-Step-10 Mean\n(goal / offspring / AAP phase)"),
        (0, 2, "cum_mlh", "MLH Object: Cumulative Hyp-Steps\n(total non-pruned evals / episode)"),
        (1, 0, "mean_all", "All Objects: Full-Episode Mean\n(non-pruned hypotheses / step)"),
        (1, 1, "post10_mean_all", "All Objects: Post-Step-10 Mean\n(goal / offspring / AAP phase)"),
        (1, 2, "cum_all", "All Objects: Cumulative Hyp-Steps\n(total non-pruned evals / episode)"),
    ]

    x = np.arange(len(suites))
    width = 0.25

    for r, c, col, title in panels:
        ax = axes[r, c]
        for ci, cond in enumerate(CONDITIONS):
            means = []
            sems = []
            for s in suites:
                vals = df[(df["suite"] == s) & (df["condition"] == cond)][col].dropna()
                means.append(float(vals.mean()) if len(vals) else 0.0)
                sems.append(
                    float(vals.std(ddof=1) / np.sqrt(len(vals)))
                    if len(vals) > 1
                    else 0.0
                )
            offset = (ci - 1) * width
            bars = ax.bar(
                x + offset,
                means,
                width=width * 0.92,
                yerr=sems,
                capsize=2.5,
                color=COND_COLORS[cond],
                alpha=0.88,
                label=COND_LABELS[cond] if (r == 0 and c == 0) else None,
                edgecolor="white",
                linewidth=0.6,
            )
            # Annotate % change vs Main on Offspring & Offspring+AAP bars
            if cond != "main":
                comp = (
                    "Offspring vs Main" if cond == "offspring" else "AAP vs Main"
                )
                for si, s in enumerate(suites):
                    sub = suite_df[
                        (suite_df["suite"] == s)
                        & (suite_df["metric"] == col)
                        & (suite_df["comparison"] == comp)
                    ]
                    if sub.empty:
                        continue
                    pct = float(sub["pct_change_mean"].iloc[0])
                    pval = float(sub["wilcoxon_p"].iloc[0])
                    stars = (
                        "***"
                        if pval < 1e-3
                        else ("**" if pval < 1e-2 else ("*" if pval < 0.05 else ""))
                    )
                    bar_h = bars[si].get_height() + sems[si]
                    ax.text(
                        x[si] + offset,
                        bar_h * 1.02 + 1e-6,
                        f"{pct:+.1f}%\n{stars}",
                        ha="center",
                        va="bottom",
                        fontsize=7.3,
                        fontweight="bold",
                        color=COND_COLORS[cond],
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(suites, fontsize=9.2, fontweight="bold")
        ax.set_title(title, fontsize=10.0, fontweight="bold", pad=8)
        ax.grid(axis="y", linestyle=":", alpha=0.45, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ymax = ax.get_ylim()[1]
        ax.set_ylim(0, ymax * 1.18)

    fig.suptitle(
        "Non-Pruned Hypothesis Space Size Across Conditions: MLH Object vs. All Objects\n"
        "(Core YCB Benchmarks; % labels show paired mean delta vs. Main; "
        "* p<0.05, ** p<0.01, *** p<0.001 Wilcoxon)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.5,
    )
    fig.subplots_adjust(top=0.83, bottom=0.07, left=0.06, right=0.985)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_step_trajectories(
    traj_by_key: dict[tuple[str, str], dict[str, list[float]]],
    bench_meta: list[tuple[str, str, str]],
    out_path: Path,
) -> None:
    """Plot step-by-step mean non-pruned hypotheses (steps 2..50) by suite."""
    suites = ["YCB-10 Distinct", "YCB-10 Similar", "YCB-77"]
    present_suites = [
        s for s in suites if any(su == s for _, su, _ in bench_meta)
    ]
    fig, axes = plt.subplots(
        2,
        len(present_suites),
        figsize=(5.4 * len(present_suites), 7.8),
        gridspec_kw={"hspace": 0.30, "wspace": 0.24},
    )
    if len(present_suites) == 1:
        axes = np.asarray(axes).reshape(2, 1)

    steps = np.arange(1, TRAJ_MAX_STEPS + 1)
    max_plot_step = 50

    for si, suite in enumerate(present_suites):
        benches = [b for b, su, _ in bench_meta if su == suite]
        for cond in CONDITIONS:
            sum_mlh = np.zeros(TRAJ_MAX_STEPS, dtype=np.float64)
            sum_all = np.zeros(TRAJ_MAX_STEPS, dtype=np.float64)
            cnt = np.zeros(TRAJ_MAX_STEPS, dtype=np.int64)
            for b in benches:
                if (b, cond) in traj_by_key:
                    tr = traj_by_key[(b, cond)]
                    sum_mlh += np.asarray(tr["sum_mlh"], dtype=np.float64)
                    sum_all += np.asarray(tr["sum_all"], dtype=np.float64)
                    cnt += np.asarray(tr["cnt"], dtype=np.int64)

            # Plot from step 10..50 (after initial step-1..5 burst and slope-pruning
            # cliff) where goals, offspring, and AAP actually operate; require >= 5%
            # of suite episodes (min 30) still active to avoid tiny-n tail noise.
            min_active = max(30, int(0.05 * cnt[0])) if cnt[0] > 0 else 30
            mask = (steps >= 10) & (steps <= max_plot_step) & (cnt >= min_active)
            mean_mlh = np.divide(
                sum_mlh, cnt, out=np.zeros_like(sum_mlh), where=cnt > 0
            )
            mean_all = np.divide(
                sum_all, cnt, out=np.zeros_like(sum_all), where=cnt > 0
            )
            lw = 2.2 if cond == "offspring_aap" else 1.8
            ls = "--" if cond == "main" else "-"
            axes[0, si].plot(
                steps[mask],
                mean_mlh[mask],
                color=COND_COLORS[cond],
                linewidth=lw,
                linestyle=ls,
                label=COND_LABELS[cond] if si == 0 else None,
            )
            axes[1, si].plot(
                steps[mask],
                mean_all[mask],
                color=COND_COLORS[cond],
                linewidth=lw,
                linestyle=ls,
            )

        axes[0, si].set_title(f"{suite} - MLH Object", fontsize=10.5, fontweight="bold")
        axes[1, si].set_title(
            f"{suite} - All Objects", fontsize=10.5, fontweight="bold"
        )
        for r in range(2):
            axes[r, si].grid(visible=True, linestyle=":", alpha=0.45, color="#CBD5E1")
            axes[r, si].spines["top"].set_visible(False)
            axes[r, si].spines["right"].set_visible(False)
            axes[r, si].set_xlim(10, max_plot_step)
        axes[1, si].set_xlabel(
            "Matching Step (steps 10-50, >=5% episodes active)", fontsize=9
        )

    axes[0, 0].set_ylabel(
        "Mean Non-Pruned Hypotheses\n(MLH Object)", fontsize=9.8, fontweight="bold"
    )
    axes[1, 0].set_ylabel(
        "Mean Non-Pruned Hypotheses\n(All Objects)", fontsize=9.8, fontweight="bold"
    )

    fig.suptitle(
        "Non-Pruned Hypothesis Count Over Matching Steps "
        "(Post-Burst Phase, Steps 10-50)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.5,
    )
    fig.subplots_adjust(top=0.84, bottom=0.09, left=0.08, right=0.985)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_per_benchmark_deltas(
    bench_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Horizontal bar chart of % change vs Main across every core benchmark."""
    df = bench_df.copy().reset_index(drop=True)
    y = np.arange(len(df))
    h = 0.36

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(17.5, max(5.8, 0.48 * len(df) + 1.8)),
        sharey=True,
        gridspec_kw={"wspace": 0.14},
    )
    specs = [
        ("post10_mean_mlh", "MLH Obj: Post-Step-10\nMean (% vs Main)"),
        ("cum_mlh", "MLH Obj: Cumulative\nHyp-Steps (% vs Main)"),
        ("post10_mean_all", "All Objs: Post-Step-10\nMean (% vs Main)"),
        ("cum_all", "All Objs: Cumulative\nHyp-Steps (% vs Main)"),
    ]

    for ai, (col, title) in enumerate(specs):
        ax = axes[ai]
        off_pct = df[f"{col}_pct_off_vs_main"].to_numpy(dtype=np.float64)
        aap_pct = df[f"{col}_pct_aap_vs_main"].to_numpy(dtype=np.float64)

        ax.axvline(0.0, color="#0F172A", linewidth=0.9, zorder=1)
        ax.barh(
            y - h / 2,
            off_pct,
            height=h * 0.9,
            color=COND_COLORS["offspring"],
            alpha=0.85,
            label="Offspring Only vs Main" if ai == 0 else None,
            zorder=2,
        )
        ax.barh(
            y + h / 2,
            aap_pct,
            height=h * 0.9,
            color=COND_COLORS["offspring_aap"],
            alpha=0.88,
            label="Offspring + AAP vs Main" if ai == 0 else None,
            zorder=2,
        )
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=8)
        ax.set_xlabel("% Change vs. Main", fontsize=9)
        ax.grid(axis="x", linestyle=":", alpha=0.45, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df["short"].tolist(), fontsize=9.0, fontweight="bold")
    axes[0].invert_yaxis()

    fig.suptitle(
        "Per-Benchmark Non-Pruned Hypothesis Space Delta vs. Main "
        "(Offspring Only vs. Offspring + AAP)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=2,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.5,
    )
    fig.subplots_adjust(top=0.85, bottom=0.09, left=0.14, right=0.985)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Quantify non-pruned hypothesis space size across Main, Offspring, "
            "and Offspring+AAP on core YCB benchmarks."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=12,
        help="Parallel worker processes per benchmark-condition run (default: 12).",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=None,
        help="Optional subset of benchmark names to run (default: all 15 core YCB).",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=CONDITIONS,
        default=None,
        help="Optional subset of conditions to run (default: all 3).",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional cap on episodes per benchmark (for quick smoke tests).",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Ignore cached per-benchmark CSVs and re-run simulations.",
    )
    parser.add_argument(
        "--worker-spec",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.worker_spec is not None:
        spec = json.loads(args.worker_spec.read_text())
        # Restore tuples for MuJoCo hashable scale/position/rotation keys
        for ep in spec["specs"]:
            ep["positions"] = [tuple(p) for p in ep["positions"]]
            ep["rotations"] = [tuple(r) for r in ep["rotations"]]
            ep["scales"] = [tuple(s) for s in ep["scales"]]
        rows, traj = _run_shard_worker(
            (spec["bench"], spec["condition"], spec["specs"])
        )
        Path(spec["out_file"]).write_text(json.dumps({"rows": rows, "traj": traj}))
        return
    out_dir = args.output_dir
    cache_dir = out_dir / "raw_runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.benchmarks:
        selected = [b for b in CORE_YCB_BENCHMARKS if b[0] in set(args.benchmarks)]
    else:
        selected = list(CORE_YCB_BENCHMARKS)

    run_conds = args.conditions if args.conditions else list(CONDITIONS)
    print(
        f"Running hypothesis-space analysis on {len(selected)} benchmarks x "
        f"{len(run_conds)} conditions (workers={args.workers}) -> {out_dir}",
        flush=True,
    )
    t_start = time.perf_counter()

    dfs: list[pd.DataFrame] = []
    traj_by_key: dict[tuple[str, str], dict[str, list[float]]] = {}
    for bi, (bench, suite, _short) in enumerate(selected, start=1):
        print(f"\n[{bi}/{len(selected)}] {bench} ({suite})", flush=True)
        for cond in run_conds:
            df_bc, traj_bc = run_benchmark_condition(
                bench,
                cond,
                cache_dir,
                workers=args.workers,
                max_episodes=args.max_episodes,
                force_rerun=args.force_rerun,
            )
            dfs.append(df_bc)
            traj_by_key[(bench, cond)] = traj_bc

    if len(run_conds) < len(CONDITIONS):
        print(
            f"\nCached {len(run_conds)} condition(s) in "
            f"{(time.perf_counter() - t_start) / 60:.1f} min.",
            flush=True,
        )
        return

    all_df = pd.concat(dfs, ignore_index=True)
    all_df.to_csv(out_dir / "all_episodes_hypothesis_space.csv", index=False)

    suite_df, bench_df = build_summary_tables(all_df, selected, out_dir)

    plot_suite_comparison(
        all_df, suite_df, selected, out_dir / "01_suite_hypothesis_space_comparison.png"
    )
    plot_step_trajectories(
        traj_by_key, selected, out_dir / "02_hypothesis_count_over_steps.png"
    )
    plot_per_benchmark_deltas(
        bench_df, out_dir / "03_per_benchmark_hypothesis_deltas.png"
    )

    print(
        f"\nDone in {(time.perf_counter() - t_start) / 60:.1f} min. "
        f"Total episode rows: {len(all_df)}",
        flush=True,
    )
    print("\n=== Suite Summary (Paired Comparisons) ===")
    for suite_name in ["All Core YCB", "YCB-10 Distinct", "YCB-10 Similar", "YCB-77"]:
        sub = suite_df[suite_df["suite"] == suite_name]
        if sub.empty:
            continue
        print(f"\n--- {suite_name} ---")
        for _, r in sub.iterrows():
            print(
                f"  {r['metric']:16s} | {r['comparison']:18s} | "
                f"{r['mean_a']:9.1f} -> {r['mean_b']:9.1f} "
                f"({r['pct_change_mean']:+6.2f}%, med {r['pct_change_median']:+6.2f}%, "
                f"p={_fmt_p(r['wilcoxon_p'])}, n={int(r['n'])})"
            )


if __name__ == "__main__":
    main()
