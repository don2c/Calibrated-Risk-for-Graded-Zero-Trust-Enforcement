"""Audit causal and split-stage properties of processed context windows."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import config


STAGES = {0: "train", 1: "validation", 2: "test"}


def audit_dataset(ds: str):
    data_path = Path(config.DATA) / f"{ds}.npz"
    aux_path = Path(config.DATA) / f"{ds}_aux.npz"
    with np.load(data_path) as data:
        split = data["split"].astype(np.int8)
        ctx = data["ctx"].astype(np.int64)

    anchors = np.arange(len(split), dtype=np.int64)
    if not np.array_equal(ctx[:, -1], anchors):
        raise ValueError(f"{ds}: final context position is not the anchor flow")

    prior = ctx[:, :-1]
    valid = prior >= 0
    anchor_matrix = np.broadcast_to(anchors[:, None], prior.shape)
    causal_violations = int(np.count_nonzero(valid & (prior >= anchor_matrix)))
    context_edges = int(np.count_nonzero(valid))

    stage_matrix = np.full(prior.shape, -1, dtype=np.int8)
    stage_matrix[valid] = split[prior[valid]]
    anchor_stage = np.broadcast_to(split[:, None], prior.shape)
    heldout_into_earlier_stage = valid & (stage_matrix > anchor_stage)

    transitions = {}
    for anchor_value, anchor_name in STAGES.items():
        for context_value, context_name in STAGES.items():
            transitions[f"{anchor_name}_anchor__{context_name}_context"] = int(
                np.count_nonzero(valid & (anchor_stage == anchor_value) & (stage_matrix == context_value))
            )

    destination_mismatches = None
    if aux_path.exists():
        with np.load(aux_path, allow_pickle=True) as aux:
            destination = aux["dst"]
        destination_mismatches = int(
            np.count_nonzero(valid & (destination[np.where(valid, prior, 0)] != destination[:, None]))
        )

    return {
        "dataset": ds,
        "flows": int(len(split)),
        "context_edges_excluding_anchor": context_edges,
        "causal_violations": causal_violations,
        "destination_mismatches": destination_mismatches,
        "heldout_context_edges_into_earlier_stage": int(np.count_nonzero(heldout_into_earlier_stage)),
        "stage_transitions": transitions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", default=["unsw", "ddos", "ddosx"])
    parser.add_argument("--output", default=str(Path(config.RESULTS) / "context_audit.json"))
    parser.add_argument("--strict-stage-isolation", action="store_true")
    args = parser.parse_args()

    report = {}
    for ds in args.datasets:
        report[ds] = audit_dataset(ds)
        print(json.dumps(report[ds], indent=2))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")

    invalid = [
        ds for ds, result in report.items()
        if result["causal_violations"]
        or (result["destination_mismatches"] not in (None, 0))
        or (args.strict_stage_isolation and result["heldout_context_edges_into_earlier_stage"])
    ]
    if invalid:
        raise SystemExit(f"context audit failed for: {', '.join(invalid)}")


if __name__ == "__main__":
    main()
