# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Build exact subgraph object models by pruning learned superset graphs.

Given a Monty pretrained ``model.pt`` containing naturally trained
``a_letter_i`` and ``c_mug`` models, replaces ``b_vertical_bar`` and ``d_cup``
with strict subgraphs created by pruning:
  - the dot nodes (``y > y_dot_cutoff``) from ``a_letter_i`` -> ``b_vertical_bar``
  - the handle nodes (``hypot(x, z) > body_radius_cutoff``) from ``c_mug`` -> ``d_cup``

This guarantees that the shared stem/body nodes, features, and sampling density
are 100% identical between each subgraph/superset pair, eliminating training
coverage and self-occlusion artifacts in control experiments.

Usage:
    python tools/absent_attended_percept_demo/prune_subgraph_models.py --all
    python tools/absent_attended_percept_demo/prune_subgraph_models.py \
        --model-path /path/to/pretrained/model.pt
"""

from __future__ import annotations

import argparse
import copy
import os
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from scipy.spatial import cKDTree
from sklearn.neighbors import kneighbors_graph

from tbp.monty.frameworks.models.object_model import GraphObjectModel
from tbp.monty.frameworks.utils.graph_matching_utils import get_correct_k_n
from tbp.monty.frameworks.utils.object_model_utils import NumpyGraph

# Canonical object center used during Monty pretraining: (0.0, 1.5, 0.0)
OBJECT_CENTER_Y = 1.5
# Stem top is y = 1.5 + 0.0096 = 1.5096; dot bottom is y = 1.5 + 0.0164 = 1.5164.
DEFAULT_DOT_Y_CUTOFF = OBJECT_CENTER_Y + 0.0130
# Cylindrical mug body has radius 0.040 m; handle extends along +X beyond 0.040 m.
DEFAULT_BODY_RADIUS_CUTOFF = 0.0415

DEFAULT_MODEL_RUNS = (
    "pretrain_subgraph_objects_dist_agent",
    "pretrain_subgraph_objects_surf_agent",
)


def prune_graph_object_model(
    superset_model: GraphObjectModel,
    subgraph_id: str,
    keep_mask: npt.NDArray[np.bool_],
) -> GraphObjectModel:
    """Create a valid ``GraphObjectModel`` retaining only ``keep_mask`` nodes.

    Rebuilds ``node_ids``, k-NN ``edge_index``, ``edge_attr`` (displacements or
    PPF if ``superset_model.has_ppf``), and internal KDTree so the pruned model
    matches a natively built Monty graph.

    Returns:
        Newly constructed ``GraphObjectModel`` for ``subgraph_id``.

    Raises:
        ValueError: If ``keep_mask`` retains zero nodes.
    """
    n_keep = int(np.sum(keep_mask))
    if n_keep == 0:
        raise ValueError(
            f"Pruning {superset_model.object_id} -> {subgraph_id} left 0 nodes."
        )

    x = np.asarray(superset_model.x[keep_mask], dtype=np.float32).copy()
    pos = np.asarray(superset_model.pos[keep_mask], dtype=np.float32).copy()
    norm = np.asarray(superset_model.norm[keep_mask], dtype=np.float32).copy()
    feature_mapping = copy.deepcopy(superset_model.feature_mapping)

    # Renumber node_ids sequentially [0 .. n_keep - 1]
    if "node_ids" in feature_mapping:
        ni_start, ni_end = feature_mapping["node_ids"]
        x[:, ni_start:ni_end] = np.arange(n_keep, dtype=np.float32).reshape(-1, 1)

    graph = NumpyGraph(
        dict(x=x, pos=pos, norm=norm, feature_mapping=feature_mapping)
    )

    k_n = getattr(superset_model, "k_n", None)
    if k_n is not None and n_keep > 1:
        effective_k = get_correct_k_n(k_n, n_keep)
        scipy_graph = kneighbors_graph(
            pos, n_neighbors=effective_k, include_self=False
        )
        coo = scipy_graph.tocoo()
        edge_index = np.vstack([coo.row, coo.col]).astype(np.int32)
        displacements = pos[edge_index[1]] - pos[edge_index[0]]
        graph.edge_index = edge_index
        graph.edge_attr = np.asarray(displacements, dtype=np.float32)

    pruned = GraphObjectModel(object_id=subgraph_id)
    pruned.k_n = k_n
    pruned.graph_delta_thresholds = copy.deepcopy(
        getattr(superset_model, "graph_delta_thresholds", None)
    )
    pruned.set_graph(graph)
    if getattr(superset_model, "has_ppf", False):
        pruned.add_ppf_to_graph()
    return pruned


def prune_pretrained_checkpoint(
    model_path: Path,
    output_path: Path | None = None,
    *,
    dot_y_cutoff: float = DEFAULT_DOT_Y_CUTOFF,
    body_radius_cutoff: float = DEFAULT_BODY_RADIUS_CUTOFF,
    backup_unpruned: bool = True,
) -> Path:
    """Replace ``vertical_bar`` and ``cup`` with pruned subgraphs in ``model.pt``.

    Returns:
        Path to the written pruned checkpoint.

    Raises:
        KeyError: If a required superset graph (``letter_i`` or ``mug``) is missing.
        ValueError: If pruning removes zero nodes for a channel.
    """
    model_path = model_path.expanduser().resolve()
    target_path = (
        output_path.expanduser().resolve() if output_path is not None else model_path
    )

    if backup_unpruned and target_path == model_path:
        backup_path = model_path.with_name("model_unpruned.pt")
        if not backup_path.exists():
            shutil.copy2(model_path, backup_path)
            print(f"Backed up original unpruned checkpoint to: {backup_path}")

    state = torch.load(model_path, weights_only=False)

    specs: list[tuple[str, str, Callable[[npt.NDArray], npt.NDArray[np.bool_]]]] = [
        ("a_letter_i", "b_vertical_bar", lambda pos: pos[:, 1] <= dot_y_cutoff),
        (
            "c_mug",
            "d_cup",
            lambda pos: np.hypot(pos[:, 0], pos[:, 2]) <= body_radius_cutoff,
        ),
    ]

    for lm_idx, lm_state in state["lm_dict"].items():
        gm = lm_state["graph_memory"]
        print(f"=== LM {lm_idx}: {model_path.parent.parent.name} ===")
        for sup_id, sub_id, keep_fn in specs:
            if sup_id not in gm:
                raise KeyError(
                    f"Superset graph '{sup_id}' not found in LM {lm_idx} "
                    f"(available: {list(gm.keys())})."
                )
            pruned_channels: dict[str, GraphObjectModel] = {}
            for chan, sup_model in gm[sup_id].items():
                pos = sup_model.pos
                keep_mask = np.asarray(keep_fn(pos), dtype=bool)
                n_removed = int(np.sum(~keep_mask))
                if n_removed == 0:
                    raise ValueError(
                        f"Pruning {sup_id}[{chan}] -> {sub_id} removed 0 nodes! "
                        "Check cutoff thresholds."
                    )
                pruned_model = prune_graph_object_model(sup_model, sub_id, keep_mask)
                pruned_channels[chan] = pruned_model

                # Verify exact 0.0000 mm subset identity
                max_nn = float(
                    cKDTree(sup_model.pos).query(pruned_model.pos, k=1)[0].max()
                )
                assert max_nn < 1e-6, f"Expected exact subset, got max_nn={max_nn}"

                p = pruned_model.pos
                print(
                    f"  {sup_id:10s} ({len(pos):4d} nodes) -> {sub_id:12s} "
                    f"({len(p):4d} nodes, pruned {n_removed:3d}) [{chan}] | "
                    f"x:[{p[:,0].min():+.4f},{p[:,0].max():+.4f}] "
                    f"y:[{p[:,1].min():+.4f},{p[:,1].max():+.4f}] "
                    f"max_NN={max_nn:.6f}m"
                )

            gm[sub_id] = pruned_channels
            if "target_to_graph_id" in lm_state:
                lm_state["target_to_graph_id"][sub_id] = {sub_id}
            if "graph_id_to_target" in lm_state:
                lm_state["graph_id_to_target"][sub_id] = {sub_id}

        # Preserve deterministic superset-first key order in graph_memory
        desired_order = [
            "a_letter_i",
            "b_vertical_bar",
            "c_mug",
            "d_cup",
        ]
        ordered = {k: gm[k] for k in desired_order if k in gm}
        for k, v in gm.items():
            if k not in ordered:
                ordered[k] = v
        lm_state["graph_memory"] = ordered

    target_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, target_path)
    print(f"Saved pruned checkpoint to: {target_path}\n")
    return target_path


def main() -> None:
    default_models = Path(
        os.environ.get("MONTY_MODELS", "~/tbp/results/monty/pretrained_models")
    ).expanduser()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to a single pretrained model.pt to prune.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Optional output path (defaults to updating --model-path in place).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Prune both pretrain_subgraph_objects_dist_agent and _surf_agent.",
    )
    parser.add_argument(
        "--dot-y-cutoff",
        type=float,
        default=DEFAULT_DOT_Y_CUTOFF,
        help=(
            f"Max Y coordinate kept for vertical_bar (default: {DEFAULT_DOT_Y_CUTOFF})."
        ),
    )
    parser.add_argument(
        "--body-radius-cutoff",
        type=float,
        default=DEFAULT_BODY_RADIUS_CUTOFF,
        help=(
            "Max radial distance hypot(x, z) kept for cup "
            f"(default: {DEFAULT_BODY_RADIUS_CUTOFF})."
        ),
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not save a model_unpruned.pt backup when updating in place.",
    )
    args = parser.parse_args()

    if args.all:
        for run_name in DEFAULT_MODEL_RUNS:
            path = (
                default_models
                / "my_trained_models"
                / run_name
                / "pretrained"
                / "model.pt"
            )
            prune_pretrained_checkpoint(
                path,
                dot_y_cutoff=args.dot_y_cutoff,
                body_radius_cutoff=args.body_radius_cutoff,
                backup_unpruned=not args.no_backup,
            )
    elif args.model_path is not None:
        prune_pretrained_checkpoint(
            args.model_path,
            args.output_path,
            dot_y_cutoff=args.dot_y_cutoff,
            body_radius_cutoff=args.body_radius_cutoff,
            backup_unpruned=not args.no_backup,
        )
    else:
        parser.error("Specify either --all or --model-path.")


if __name__ == "__main__":
    main()
