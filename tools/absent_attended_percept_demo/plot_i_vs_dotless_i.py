# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Synthetic 'i' vs dotless-i visualization for top-down null observations.

Demonstrates how a top-down attention expectation at the dot location ``(0, 4.5, 0)``
produces a ``AbsentAttendedPercept`` when observing empty space above the dotless bar,
force-removing the ``i`` hypotheses that predicted a dot while clamping dotless-i
hypotheses unchanged.

Usage:
    python tools/absent_attended_percept_demo/plot_i_vs_dotless_i.py \
        --output-dir tools/absent_attended_percept_demo/output
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tbp.monty.attention.absent_attended_percept import (
    DepthObservation,
    TopDownAbsentAttendedPerceptPolicy,
)
from tbp.monty.attention.attention_system import DefaultAttentionSystem
from tbp.monty.attention.telemetry import DefaultAttentionSystemTelemetry
from tbp.monty.cmp import AttentionRegion, Message
from tbp.monty.context import RuntimeContext
from tbp.monty.experiment.primary_target import PrimaryTarget
from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.models.evidence_matching.burst_sampling import (
    BurstSamplingHypothesesUpdater,
)
from tbp.monty.frameworks.models.evidence_matching.learning_module import (
    EvidenceGraphLM,
)
from tbp.monty.geometry import SurfacePoseVectors

DOTLESS_I = "\u0131"


def make_stem_observations(y_values: list[float]) -> list[Message]:
    """Create synthetic feature-at-location observations along the Y-axis stem.

    Returns:
        List of synthetic sensor-module messages.
    """
    obs = []
    for y in y_values:
        hue = float((y / 5.0) % 1.0)
        obs.append(
            Message(
                location=np.array([0.0, float(y), 0.0]),
                morphological_features={
                    "pose_vectors": SurfacePoseVectors(
                        np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
                    ),
                    "pose_fully_defined": True,
                    "on_object": 1,
                },
                non_morphological_features={
                    "principal_curvatures_log": [0.0, 0.5],
                    "hsv": [hue, 1.0, 1.0],
                },
                confidence=1.0,
                pass_message=True,
                process_features_in_lm=True,
                sender_id="patch",
                sender_type="SM",
            )
        )
    return obs


def make_off_object_observation(location: np.ndarray) -> Message:
    """Create a raw off-object SM percept (looking into empty space).

    Returns:
        Location-only off-object sensor-module message.
    """
    return Message(
        location=location,
        morphological_features={"on_object": 0.0},
        non_morphological_features={},
        confidence=0.0,
        pass_message=True,
        process_features_in_lm=False,
        sender_id="patch",
        sender_type="SM",
    )


def build_trained_lm(ctx: RuntimeContext) -> EvidenceGraphLM:
    """Learn dotless-i (new_object0) and dotted 'i' (new_object1) into one LM.

    Returns:
        Trained EvidenceGraphLM configured with BurstSamplingHypothesesUpdater.
    """
    dotless_i_obs = make_stem_observations([0.0, 1.0, 2.0, 3.0])
    dotted_i_obs = make_stem_observations([0.0, 1.0, 2.0, 3.0, 4.5])

    lm = EvidenceGraphLM(
        max_match_distance=0.25,
        tolerances={
            "patch": {
                "hsv": [0.1, 1.0, 1.0],
                "principal_curvatures_log": [1.0, 1.0],
            }
        },
        feature_weights={"patch": {"hsv": np.array([1.0, 0.0, 0.0])}},
        max_graph_size=10.0,
        use_multithreading=False,
        hypotheses_updater_class=BurstSamplingHypothesesUpdater,
        hypotheses_updater_args=dict(
            sampling_multiplier=2.0,
            deletion_trigger_slope=-np.inf,
            sampling_burst_duration=1,
            burst_trigger_slope=1.0,
            initial_possible_poses="informed",
        ),
    )
    lm.mode = ExperimentMode.TRAIN

    target_dotless = PrimaryTarget(
        object_name="dotless_i",
        semantic_id=1,
        position=(0.0, 0.0, 0.0),
        rotation=(1.0, 0.0, 0.0, 0.0),
        euler_rotation=(0.0, 0.0, 0.0),
        quat_rotation=np.array([1.0, 0.0, 0.0, 0.0]),
        scale=(1.0, 1.0, 1.0),
    )
    lm.fixme_reset_ground_truth(primary_target=target_dotless)
    for obs in dotless_i_obs:
        lm.exploratory_step(ctx, [obs])
    lm.detected_object = "new_object0"
    lm.detected_rotation_r = None
    lm.buffer.stats["detected_location_rel_body"] = lm.buffer.current_location()
    lm.update_ltm_from_stm()
    lm.fixme_update_ground_truth()

    target_dotted = PrimaryTarget(
        object_name="dotted_i",
        semantic_id=2,
        position=(0.0, 0.0, 0.0),
        rotation=(1.0, 0.0, 0.0, 0.0),
        euler_rotation=(0.0, 0.0, 0.0),
        quat_rotation=np.array([1.0, 0.0, 0.0, 0.0]),
        scale=(1.0, 1.0, 1.0),
    )
    lm.reset_stm()
    lm.fixme_reset_ground_truth(primary_target=target_dotted)
    for obs in dotted_i_obs:
        lm.exploratory_step(ctx, [obs])
    lm.detected_object = "new_object1"
    lm.detected_rotation_r = None
    lm.buffer.stats["detected_location_rel_body"] = lm.buffer.current_location()
    lm.update_ltm_from_stm()
    lm.fixme_update_ground_truth()

    lm.mode = ExperimentMode.EVAL
    lm.reset_stm()
    lm.fixme_reset_ground_truth(primary_target=target_dotless)
    return lm


def run_demo() -> dict:
    """Run inference on dotless-i with a top-down dot check.

    Returns:
        Dictionary of model coordinates, hypotheses, and per-step curves.
    """
    ctx = RuntimeContext(rng=np.random.RandomState(42))
    lm = build_trained_lm(ctx)

    voxel_size = 0.2
    telemetry = DefaultAttentionSystemTelemetry()
    attention = DefaultAttentionSystem(
        voxel_size=voxel_size,
        absent_attended_percept_policy=TopDownAbsentAttendedPerceptPolicy(),
        telemetry=telemetry,
    )

    stem_up = make_stem_observations([0.0, 1.0, 2.0, 3.0])
    stem_return = make_stem_observations([2.0, 1.0, 0.0])
    expected_dot_loc = np.array([0.0, 4.5, 0.0])

    max_evidence: dict[str, list[float]] = {DOTLESS_I: [], "i": []}
    hyp_counts: dict[str, list[int]] = {DOTLESS_I: [], "i": []}
    step_labels = []

    # Walk up the stem (steps 0..3)
    for idx, obs in enumerate(stem_up):
        attended = attention.attend([obs])
        lm.add_lm_processing_to_buffer_stats(lm_processed=True)
        lm.matching_step(ctx, attended)
        max_evidence[DOTLESS_I].append(
            float(np.max(lm._hypotheses["new_object0"].evidence))
        )
        max_evidence["i"].append(float(np.max(lm._hypotheses["new_object1"].evidence)))
        hyp_counts[DOTLESS_I].append(lm._hypotheses["new_object0"].count)
        hyp_counts["i"].append(lm._hypotheses["new_object1"].count)
        step_labels.append(f"stem y={idx}")

    # Propose top-down attention region at expected dot location (0, 4.5, 0)
    td_region = AttentionRegion.uniform(
        locations=expected_dot_loc.reshape(1, 3),
        weight=AttentionRegion.MAX_WEIGHT,
        top_down=True,
    )
    attention.step([], [td_region])

    # Capture displaced hypothesis locations right before null pruning
    raw_void_obs = make_off_object_observation(np.array([0.0, 4.5, -5.0]))
    empty_depth = [
        DepthObservation(
            sensor_module_id="attention_patch",
            points_3d=np.empty((0, 3), dtype=np.float64),
            sensor_position=np.array([0.0, 4.5, -5.0]),
        )
    ]
    attended_null = attention.attend([raw_void_obs], depth_observations=empty_depth)
    assert attended_null[0] is not None
    assert attended_null[0].is_absent_attended_percept()
    null_loc = attended_null[0].location

    disp = null_loc - lm.buffer.last_location
    displaced_before = {
        DOTLESS_I: lm.hypotheses_updater.displace_hypotheses(
            lm._hypotheses["new_object0"], disp, "new_object0"
        ),
        "i": lm.hypotheses_updater.displace_hypotheses(
            lm._hypotheses["new_object1"], disp, "new_object1"
        ),
    }
    displacer = lm.hypotheses_updater._hypotheses_displacer
    predicted_mask = {
        DOTLESS_I: displacer.nearest_node_distances(
            displaced_before[DOTLESS_I], "new_object0", "patch"
        )
        <= displacer.max_match_distance,
        "i": displacer.nearest_node_distances(
            displaced_before["i"], "new_object1", "patch"
        )
        <= displacer.max_match_distance,
    }

    # Step 4: LM processes the AbsentAttendedPercept
    null_step_idx = len(step_labels)
    lm.add_lm_processing_to_buffer_stats(lm_processed=True)
    lm.matching_step(ctx, attended_null)
    max_evidence[DOTLESS_I].append(
        float(np.max(lm._hypotheses["new_object0"].evidence))
    )
    max_evidence["i"].append(float(np.max(lm._hypotheses["new_object1"].evidence)))
    hyp_counts[DOTLESS_I].append(lm._hypotheses["new_object0"].count)
    hyp_counts["i"].append(lm._hypotheses["new_object1"].count)
    step_labels.append("NULL (dot)")

    # Steps 5..7: Undo jump back onto stem and continue matching
    for obs in stem_return:
        attended = attention.attend([obs])
        lm.add_lm_processing_to_buffer_stats(lm_processed=True)
        lm.matching_step(ctx, attended)
        max_evidence[DOTLESS_I].append(
            float(np.max(lm._hypotheses["new_object0"].evidence))
        )
        max_evidence["i"].append(float(np.max(lm._hypotheses["new_object1"].evidence)))
        hyp_counts[DOTLESS_I].append(lm._hypotheses["new_object0"].count)
        hyp_counts["i"].append(lm._hypotheses["new_object1"].count)
        step_labels.append(f"stem y={int(obs.location[1])}")

    return {
        "models": {
            DOTLESS_I: lm.graph_memory.get_locations_in_graph("new_object0", "patch"),
            "i": lm.graph_memory.get_locations_in_graph("new_object1", "patch"),
        },
        "displaced_before": displaced_before,
        "predicted_mask": predicted_mask,
        "null_loc": null_loc,
        "voxel_size": voxel_size,
        "null_step_idx": null_step_idx,
        "step_labels": step_labels,
        "max_evidence": max_evidence,
        "hyp_counts": hyp_counts,
        "final_mlh": lm.current_mlh["graph_id"],
    }


def plot_results(data: dict, output_path: Path) -> None:
    """Render 3-panel visualization of the 'i' vs dotless-i null-observation demo."""
    fig = plt.figure(figsize=(15, 5.5), dpi=150)

    # Panel 1: 3D model nodes + displaced hypotheses on the null step
    ax3d = fig.add_subplot(1, 3, 1, projection="3d")
    offsets = {DOTLESS_I: -0.6, "i": 0.6}
    model_colors = {DOTLESS_I: "#00a0df", "i": "#ffbe31"}

    for label, x_off in offsets.items():
        pts = data["models"][label]
        ax3d.scatter(
            pts[:, 0] + x_off,
            pts[:, 1],
            pts[:, 2],
            s=110,
            color=model_colors[label],
            edgecolors="black",
            linewidths=0.8,
            label=f"Model '{label}' nodes",
            zorder=3,
        )
        hyps = data["displaced_before"][label]
        mask = data["predicted_mask"][label]
        surv = hyps.locations[~mask]
        rem = hyps.locations[mask]
        if len(surv):
            ax3d.scatter(
                surv[:, 0] + x_off + 0.12,
                surv[:, 1],
                surv[:, 2],
                s=45,
                marker="o",
                color="#008e42",
                alpha=0.8,
                label="Clamped hyp" if label == DOTLESS_I else None,
            )
        if len(rem):
            ax3d.scatter(
                rem[:, 0] + x_off + 0.12,
                rem[:, 1],
                rem[:, 2],
                s=90,
                marker="X",
                color="#f737bd",
                label="Culled hyp (predicted surface)",
                zorder=5,
            )

    nl = data["null_loc"]
    for label, x_off in offsets.items():
        ax3d.scatter(
            [nl[0] + x_off],
            [nl[1]],
            [nl[2]],
            s=180,
            marker="s",
            facecolors="none",
            edgecolors="#5d11bf",
            linewidths=2.0,
            label="Attended top-down voxel" if label == DOTLESS_I else None,
        )

    ax3d.set_xlabel("X (offset by model)")
    ax3d.set_ylabel("Y (stem -> dot)")
    ax3d.set_zlabel("Z")
    ax3d.set_zlim(-1.0, 1.0)
    ax3d.set_xlim(-1.2, 1.2)
    ax3d.set_title("Models & Hypotheses at Null Step")
    ax3d.legend(loc="upper left", fontsize=7.5)
    ax3d.view_init(elev=22, azim=-55)

    steps = np.arange(len(data["step_labels"]))
    null_idx = data["null_step_idx"]

    # Panel 2: Max (MLH) evidence over steps
    ax_ev = fig.add_subplot(1, 3, 2)
    ax_ev.axvspan(
        null_idx - 0.35, null_idx + 0.35, color="#5d11bf", alpha=0.16, label="Null step"
    )
    ax_ev.plot(
        steps,
        data["max_evidence"][DOTLESS_I],
        marker="o",
        linewidth=2.2,
        color="#00a0df",
        label=f"{DOTLESS_I} (dotless -- ground truth)",
    )
    ax_ev.plot(
        steps,
        data["max_evidence"]["i"],
        marker="s",
        linewidth=2.2,
        linestyle="--",
        color="#ffbe31",
        label="i (with dot)",
    )
    ax_ev.set_xticks(steps)
    ax_ev.set_xticklabels(data["step_labels"], rotation=35, ha="right", fontsize=8)
    ax_ev.set_ylabel("Max (MLH) Evidence")
    ax_ev.set_title("Evidence Over Steps")
    ax_ev.grid(visible=True, alpha=0.3)
    ax_ev.legend(loc="upper left", fontsize=8.5)

    # Panel 3: Hypothesis count over steps
    ax_cnt = fig.add_subplot(1, 3, 3)
    ax_cnt.axvspan(
        null_idx - 0.35, null_idx + 0.35, color="#5d11bf", alpha=0.16, label="Null step"
    )
    ax_cnt.plot(
        steps,
        data["hyp_counts"][DOTLESS_I],
        marker="o",
        linewidth=2.2,
        color="#00a0df",
        label=f"{DOTLESS_I} hypotheses",
    )
    ax_cnt.plot(
        steps,
        data["hyp_counts"]["i"],
        marker="s",
        linewidth=2.2,
        linestyle="--",
        color="#ffbe31",
        label="i hypotheses",
    )
    ax_cnt.set_xticks(steps)
    ax_cnt.set_xticklabels(data["step_labels"], rotation=35, ha="right", fontsize=8)
    ax_cnt.set_ylabel("Active Hypothesis Count")
    ax_cnt.set_title("Hypothesis Pruning at Null Step")
    ax_cnt.grid(visible=True, alpha=0.3)
    ax_cnt.legend(loc="lower left", fontsize=8.5)

    fig.suptitle(
        f"Top-Down Null Observation Disambiguates '{DOTLESS_I}' vs 'i' "
        "on Empty Space at Dot Location",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tools/absent_attended_percept_demo/output"),
        help="Directory to write generated figures.",
    )
    args = parser.parse_args()

    data = run_demo()
    out_file = args.output_dir / "i_vs_dotless_i_null_observation.png"
    plot_results(data, out_file)
    print(f"Saved figure to {out_file}")
    print(f"Final MLH: {data['final_mlh']} ('{DOTLESS_I}' == new_object0)")
    print(
        f"Max evidence '{DOTLESS_I}': "
        f"{[round(v, 2) for v in data['max_evidence'][DOTLESS_I]]}"
    )
    print(f"Max evidence 'i': {[round(v, 2) for v in data['max_evidence']['i']]}")
    print(f"Hyp counts  '{DOTLESS_I}': {data['hyp_counts'][DOTLESS_I]}")
    print(f"Hyp counts  'i': {data['hyp_counts']['i']}")


if __name__ == "__main__":
    main()
