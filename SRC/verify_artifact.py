"""Validate result files, compact predictions, statistics and exported tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

sys.path.insert(0, os.path.dirname(__file__))
import config
import predio
from audit_context import audit_dataset


ROOT = Path(config.ROOT)
RUNS = Path(config.RESULTS)
TABLES = Path(config.TABLES)
SHIPPED = ROOT / "results" / "predictions"
PATTERN = re.compile(r"^(unsw|ddos|ddosx)_(.+)_s(\d+)_pred\.npz$")
EXPECTED_TEST_COUNTS = {"unsw": 508009, "ddos": 51667, "ddosx": 258311}
EXPECTED_PREDICTIONS = {
    "unsw": {"ple_s0", "ple_s1", "ple_s2", "pleW1_s0", "full_s0", "W1_s0", "W4_s0", "W8_s0", "W32_s0", "nodecay_s0", "flat_s0", "flatW1_s0", "LR_s0", "RF_s0", "XGB_s0", "MLP_s0", "CNNBiLSTM_s0"},
    "ddos": {"ple_s0", "ple_s1", "ple_s2", "pleW1_s0", "full_s0", "W1_s0", "W4_s0", "W8_s0", "W32_s0", "nodecay_s0", "nowce_s0", "flat_s0", "flatW1_s0", "LR_s0", "RF_s0", "XGB_s0", "MLP_s0", "CNNBiLSTM_s0"},
    "ddosx": {"ple_s0", "pleW1_s0", "RF_s0", "XGB_s0", "CNNBiLSTM_s0"},
}


class Verification:
    def __init__(self):
        self.checks = []
        self.warnings = []
        self.errors = []
        self.compact_differences = []

    def check(self, condition, name, detail=""):
        record = {"name": name, "status": "pass" if condition else "fail"}
        if detail:
            record["detail"] = detail
        self.checks.append(record)
        if not condition:
            self.errors.append(f"{name}: {detail}" if detail else name)


def close(a, b, tolerance=2e-5):
    return bool(np.isclose(float(a), float(b), atol=tolerance, rtol=tolerance))


def prediction_paths():
    paths = {}
    for directory in [SHIPPED, RUNS]:
        if not directory.exists():
            continue
        for path in directory.glob("*_pred.npz"):
            paths[path.name] = path
    return [paths[name] for name in sorted(paths)]


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def verify_predictions(verification):
    reference = {}
    seen = {dataset: set() for dataset in EXPECTED_PREDICTIONS}
    checked = 0
    for path in prediction_paths():
        match = PATTERN.match(path.name)
        verification.check(match is not None, "prediction filename", path.name)
        if match is None:
            continue
        ds, tag, seed_text = match.groups()
        seed = int(seed_text)
        seen[ds].add(f"{tag}_s{seed}")
        with np.load(path) as archive:
            verification.check("te" in archive.files, "prediction indices present", path.name)
            verification.check("y" in archive.files, "true labels present", path.name)
            verification.check("yhat" in archive.files or "P" in archive.files, "predicted labels present", path.name)
            te = archive["te"].astype(np.int64)
            true = archive["y"].astype(np.int64)
            predicted = archive["yhat"].astype(np.int64) if "yhat" in archive.files else archive["P"].astype(np.float32).argmax(1)

        verification.check(len(te) == EXPECTED_TEST_COUNTS[ds], "test count", f"{path.name}: {len(te)}")
        verification.check(len(te) == len(true) == len(predicted), "prediction lengths", path.name)
        verification.check(bool(np.all(np.diff(te) > 0)), "strictly increasing test indices", path.name)
        verification.check(len(np.unique(te)) == len(te), "unique test indices", path.name)

        if ds not in reference:
            reference[ds] = (te, true)
        else:
            verification.check(np.array_equal(te, reference[ds][0]), "aligned test indices", path.name)
            verification.check(np.array_equal(true, reference[ds][1]), "aligned true labels", path.name)

        classes = predio.meta(ds)["classes"]
        label_count = len(classes)
        verification.check(bool(np.all((true >= 0) & (true < label_count))), "true-label range", path.name)
        verification.check(bool(np.all((predicted >= 0) & (predicted < label_count))), "predicted-label range", path.name)

        result_path = RUNS / f"{ds}_{tag}_s{seed}.json"
        verification.check(result_path.exists(), "matching metrics JSON", str(result_path.relative_to(ROOT)) if result_path.exists() else result_path.name)
        if not result_path.exists():
            continue
        saved = read_json(result_path)
        binary_true = (true != 0).astype(np.int8)
        binary_predicted = (predicted != 0).astype(np.int8)
        normal = binary_true == 0
        attack = binary_true == 1
        computed = {
            "acc": accuracy_score(true, predicted),
            "macro_f1": f1_score(true, predicted, labels=np.arange(label_count), average="macro", zero_division=0),
            "macro_p": precision_score(true, predicted, labels=np.arange(label_count), average="macro", zero_division=0),
            "macro_r": recall_score(true, predicted, labels=np.arange(label_count), average="macro", zero_division=0),
            "weighted_f1": f1_score(true, predicted, labels=np.arange(label_count), average="weighted", zero_division=0),
            "mcc": matthews_corrcoef(true, predicted),
            "dr": binary_predicted[attack].mean(),
            "fpr": binary_predicted[normal].mean(),
        }
        for metric, value in computed.items():
            difference = abs(float(saved.get(metric, np.inf)) - float(value))
            verification.check(metric in saved and difference <= 5e-3, f"metric {metric}", f"{path.name}: saved={saved.get(metric)} recomputed={value}")
            if metric in saved and difference > 2e-5:
                verification.compact_differences.append((path.name, metric, difference))
        if "per_class_f1" in saved:
            per_class = f1_score(true, predicted, labels=np.arange(label_count), average=None, zero_division=0)
            max_difference = float(np.max(np.abs(np.asarray(saved["per_class_f1"]) - per_class)))
            verification.check(max_difference <= 5e-3, "per-class F1", f"{path.name}: max difference={max_difference}")
            if max_difference > 2e-5:
                verification.compact_differences.append((path.name, "per-class F1", max_difference))
        checked += 1

    for ds, required in EXPECTED_PREDICTIONS.items():
        missing = sorted(required - seen[ds])
        verification.check(not missing, "required prediction set", f"{ds}: missing {missing}" if missing else ds)

    rf = predio.load("ddosx_RF_s0_pred.npz", "ddosx")
    if rf is not None:
        _, predicted, true = rf
        verification.check(not np.any(predicted == 4), "unseen-class probability alignment", "cross-day RandomForest must not emit absent Portmap class")
        known = true != 4
        score = f1_score(true[known], predicted[known], labels=[0, 1, 2, 3, 5, 6, 7], average="macro")
    else:
        score = None
    if verification.compact_differences:
        files = {entry[0] for entry in verification.compact_differences}
        maximum = max(entry[2] for entry in verification.compact_differences)
        verification.warnings.append(
            f"legacy compact labels differ from full-precision run metrics in {len(files)} files; maximum absolute metric difference is {maximum:.6g}"
        )
    return checked, score


def verify_statistics(verification):
    path = RUNS / "stats.json"
    try:
        display_path = path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        display_path = str(path)
    verification.check(path.exists(), "statistics file", display_path)
    if not path.exists():
        return
    stats = read_json(path)
    for ds, values in stats.items():
        runs = []
        for seed in range(3):
            run = RUNS / f"{ds}_ple_s{seed}.json"
            if run.exists():
                runs.append(read_json(run))
        verification.check(len(runs) == values["n_seeds"], "seed count", ds)
        if runs:
            for metric in ["acc", "macro_f1", "macro_p", "macro_r", "weighted_f1", "mcc", "dr", "fpr", "auc"]:
                observed = np.asarray([run[metric] for run in runs])
                verification.check(close(values[metric][0], observed.mean(), 1e-12), f"statistics mean {metric}", ds)
                verification.check(close(values[metric][1], observed.std(), 1e-12), f"statistics std {metric}", ds)

        main = predio.load(f"{ds}_ple_s0_pred.npz", ds)
        if main is None:
            continue
        te, predicted, true = main
        correct_main = predicted == true
        for baseline, saved in values["mcnemar"].items():
            other = predio.load(f"{ds}_{baseline}_s0_pred.npz", ds)
            if other is None:
                continue
            teb, predicted_b, true_b = other
            verification.check(np.array_equal(te, teb) and np.array_equal(true, true_b), "McNemar alignment", f"{ds}/{baseline}")
            correct_baseline = predicted_b == true
            htta_only = int(np.count_nonzero(correct_main & ~correct_baseline))
            baseline_only = int(np.count_nonzero(~correct_main & correct_baseline))
            statistic = (abs(htta_only - baseline_only) - 1) ** 2 / max(htta_only + baseline_only, 1)
            p_value = float(chi2.sf(statistic, 1))
            verification.check(saved["htta_only"] == htta_only and saved["base_only"] == baseline_only, "McNemar discordant counts", f"{ds}/{baseline}")
            verification.check(close(saved["chi2"], statistic, 1e-12), "McNemar statistic", f"{ds}/{baseline}")
            verification.check(close(saved["p"], p_value, 1e-12), "McNemar p-value", f"{ds}/{baseline}")


def verify_tables(verification):
    required = {
        "table1_capability_comparison.csv",
        "table2_benchmarks.csv",
        "table3_detection_results.csv",
        "table4_published_results.csv",
        "table5_enforcement_results.csv",
        "figure4_enforcement_tradeoff.csv",
        "figure5a_training_curve.csv",
        "figure5b_window_sensitivity.csv",
        "figure5c_ablation.csv",
        "robustness.csv",
        "cross_day_results.csv",
        "aabac_sensitivity.csv",
        "statistical_tests_mcnemar.csv",
    }
    present = {path.name for path in TABLES.glob("*.csv")}
    missing = sorted(required - present)
    verification.check(not missing, "machine-readable result tables", f"missing {missing}" if missing else f"{len(present)} CSV files")
    for name in sorted(required & present):
        verification.check((TABLES / name).stat().st_size > 20, "non-empty table", name)


def verify_checksums(verification):
    checksum_file = ROOT / "REFERENCE_SHA256SUMS"
    if not checksum_file.exists():
        verification.warnings.append("REFERENCE_SHA256SUMS is absent")
        return
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split(maxsplit=1)
        relative = relative.lstrip("* ")
        path = ROOT / relative
        if not path.exists():
            verification.check(False, "reference checksum target", relative)
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        verification.check(actual == digest, "reference checksum", relative)


def verify_context(verification):
    reports = {}
    missing = []
    for ds in ["unsw", "ddos", "ddosx"]:
        path = Path(config.DATA) / f"{ds}.npz"
        if not path.exists():
            missing.append(ds)
            continue
        report = audit_dataset(ds)
        reports[ds] = report
        verification.check(report["causal_violations"] == 0, "causal context", ds)
        verification.check(report["destination_mismatches"] in (None, 0), "destination-consistent context", ds)
        if report["heldout_context_edges_into_earlier_stage"]:
            verification.warnings.append(
                f"{ds} has {report['heldout_context_edges_into_earlier_stage']} earlier held-out covariate edges in train/validation context windows"
            )
    if missing:
        verification.warnings.append(f"context audit not executed for missing processed datasets: {', '.join(missing)}")
    return reports


def main():
    parser = argparse.ArgumentParser()
    default_report = Path(config.RESULTS).parent / "verification.json"
    parser.add_argument("--report", default=os.environ.get("HTTA_VERIFICATION", str(default_report)))
    parser.add_argument("--skip-checksums", action="store_true")
    args = parser.parse_args()

    verification = Verification()
    prediction_count, rf_known_macro_f1 = verify_predictions(verification)
    verify_statistics(verification)
    verify_tables(verification)
    if not args.skip_checksums:
        verify_checksums(verification)
    context = verify_context(verification)

    report = {
        "status": "pass" if not verification.errors else "fail",
        "prediction_files_checked": prediction_count,
        "crossday_random_forest_known_class_macro_f1": rf_known_macro_f1,
        "checks_passed": sum(item["status"] == "pass" for item in verification.checks),
        "checks_failed": sum(item["status"] == "fail" for item in verification.checks),
        "warnings": verification.warnings,
        "errors": verification.errors,
        "context_audit": context,
        "checks": verification.checks,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"verification {report['status']}: {report['checks_passed']} passed, {report['checks_failed']} failed")
    for warning in report["warnings"]:
        print(f"warning: {warning}")
    if verification.errors:
        for error in verification.errors:
            print(f"error: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
