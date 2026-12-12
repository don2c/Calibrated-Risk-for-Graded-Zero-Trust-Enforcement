"""Export every manuscript table and the data behind result figures as CSV.

Tables 1, 2 and 4 contain study-design or literature-review data.  Tables 3
and 5, the supplementary result tables, and the plot data are derived from the
JSON and compact prediction files in ``results/``.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(__file__))
import config
import predio


R = Path(config.RESULTS)
OUT = Path(config.TABLES)
OUT.mkdir(parents=True, exist_ok=True)


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def result(ds: str, tag: str, seed: int = 0):
    path = R / f"{ds}_{tag}_s{seed}.json"
    return read_json(path) if path.exists() else None


def write_csv(name: str, rows: list[dict], fields: list[str] | None = None):
    if not rows:
        raise ValueError(f"refusing to write empty table {name}")
    fields = fields or list(rows[0])
    path = OUT / name
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def percent(value, digits=4):
    return round(100.0 * float(value), digits)


def sweep_at(policy, mode, delta):
    rows = policy["sweep"][mode]
    return min(rows, key=lambda row: abs(float(row[0]) - delta))


def static_tables():
    capability_rows = [
        {"work": "Xin and Xu [38]", "feature_hierarchy": "no", "temporal": "no", "leakage_aware": "partial", "calibrated": "yes", "abac_or_zero_trust": "no", "enforcement_evaluation": "no"},
        {"work": "TransNeSt [47]", "feature_hierarchy": "partial", "temporal": "partial", "leakage_aware": "no", "calibrated": "no", "abac_or_zero_trust": "no", "enforcement_evaluation": "no"},
        {"work": "TE2T [7]", "feature_hierarchy": "no", "temporal": "no", "leakage_aware": "no", "calibrated": "no", "abac_or_zero_trust": "partial", "enforcement_evaluation": "no"},
        {"work": "TCG-IDS [37]", "feature_hierarchy": "no", "temporal": "yes", "leakage_aware": "no", "calibrated": "no", "abac_or_zero_trust": "no", "enforcement_evaluation": "no"},
        {"work": "A-THENA [29]", "feature_hierarchy": "no", "temporal": "yes", "leakage_aware": "no", "calibrated": "no", "abac_or_zero_trust": "no", "enforcement_evaluation": "no"},
        {"work": "ElSalamony et al. [11]", "feature_hierarchy": "no", "temporal": "yes", "leakage_aware": "partial", "calibrated": "no", "abac_or_zero_trust": "no", "enforcement_evaluation": "no"},
        {"work": "Jeong and Yang [21]", "feature_hierarchy": "no", "temporal": "no", "leakage_aware": "no", "calibrated": "no", "abac_or_zero_trust": "yes", "enforcement_evaluation": "partial"},
        {"work": "Ma and Chiu [26]", "feature_hierarchy": "no", "temporal": "no", "leakage_aware": "no", "calibrated": "no", "abac_or_zero_trust": "yes", "enforcement_evaluation": "partial"},
        {"work": "This work", "feature_hierarchy": "yes", "temporal": "yes", "leakage_aware": "yes", "calibrated": "yes", "abac_or_zero_trust": "yes", "enforcement_evaluation": "yes"},
    ]
    write_csv("table1_capability_comparison.csv", capability_rows)

    benchmark_rows = [
        {"dataset": "UNSW-NB15", "total_flows": 2540047, "classes": 10, "numeric_features": 35, "categorical_features": 3, "split": "deciles 0-6/7/8-9", "train_flows_used": 372731, "validation_flows_used": 109455, "test_flows": 508009, "test_attack_share_percent": 19.5, "note": "training and validation retain every attack plus 200000/60000 sampled normal flows"},
        {"dataset": "CICDDoS2019", "total_flows": 258311, "classes": 8, "numeric_features": 65, "categorical_features": 1, "split": "per-class 70/10/20", "train_flows_used": 180814, "validation_flows_used": 25830, "test_flows": 51667, "test_attack_share_percent": 79.7, "note": "all sampled flows"},
        {"dataset": "CICDDoS2019-X", "total_flows": 428396, "classes": 8, "numeric_features": 65, "categorical_features": 1, "split": "12 January / 11 March", "train_flows_used": 153073, "validation_flows_used": 17012, "test_flows": 258311, "test_attack_share_percent": 79.7, "note": "Portmap is unseen during training"},
    ]
    write_csv("table2_benchmarks.csv", benchmark_rows)

    prior_rows = [
        {"work": "TE2T [7]", "dataset": "UNSW", "protocol": "random", "reported_result": "Acc 99.27, F1 99.22"},
        {"work": "TransNeSt [47]", "dataset": "UNSW", "protocol": "random", "reported_result": "F1 91.92"},
        {"work": "Chinnasamy [9]", "dataset": "UNSW", "protocol": "random", "reported_result": "approximately 99 (multi-class)"},
        {"work": "ElSalamony [11]", "dataset": "UNSW", "protocol": "per-destination 80/20", "reported_result": "Acc 90, macro-F1 82"},
        {"work": "HTTA", "dataset": "UNSW", "protocol": "chronological", "reported_result": "Acc 95.75, macro-F1 53.81"},
        {"work": "Kanagaraj [24]", "dataset": "DDoS19", "protocol": "5-fold CV", "reported_result": "Acc 99.95"},
        {"work": "Hayouni [16]", "dataset": "DDoS19", "protocol": "random", "reported_result": "Acc >99 (7/13 classes)"},
        {"work": "Angulo [4]", "dataset": "DDoS19", "protocol": "held-out, 9 classes", "reported_result": "Acc 91.26, macro-F1 92.01"},
        {"work": "Samwel [32]", "dataset": "DDoS19", "protocol": "chronological", "reported_result": "weighted F1 84.7"},
        {"work": "HTTA", "dataset": "DDoS19", "protocol": "chronological per class", "reported_result": "Acc 99.05, macro-F1 85.52"},
    ]
    write_csv("table4_published_results.csv", prior_rows)


def detection_table():
    models = [
        ("Logistic regression", "LR", False),
        ("Random forest", "RF", False),
        ("XGBoost", "XGB", False),
        ("MLP", "MLP", False),
        ("CNN-BiLSTM (W=16)", "CNNBiLSTM", False),
        ("Flat-Transformer", "flatW1", False),
        ("HTTA", "ple", True),
    ]
    rows = []
    for ds, label in [("unsw", "UNSW-NB15"), ("ddos", "CICDDoS2019")]:
        for model, tag, multi_seed in models:
            runs = [result(ds, tag, seed) for seed in range(3 if multi_seed else 1)]
            runs = [run for run in runs if run is not None]
            if not runs:
                continue
            row = {"dataset": label, "model": model, "seeds": len(runs)}
            for metric in ["acc", "macro_p", "macro_r", "macro_f1", "mcc", "fpr"]:
                values = np.asarray([run[metric] for run in runs], dtype=float)
                scale = 1.0 if metric == "mcc" else 100.0
                row[f"{metric}_mean"] = round(float(values.mean() * scale), 6)
                row[f"{metric}_sd"] = round(float(values.std() * scale), 6) if len(values) > 1 else ""
            rows.append(row)
    write_csv("table3_detection_results.csv", rows)


def enforcement_table():
    policy = read_json(R / "aabac_unsw_ple.json")
    specs = [
        ("IDS-gated (arg-max)", "argmax", None),
        ("Static bands on r", "static", 0.0),
        ("Static bands on r", "static", 0.35),
        ("A-ABAC without trust", "notrust", 0.0),
        ("A-ABAC", "full", 0.0),
        ("A-ABAC without trust", "notrust", 0.30),
        ("A-ABAC", "full", 0.35),
        ("A-ABAC without trust", "notrust", 0.45),
        ("A-ABAC", "full", 0.45),
    ]
    rows = []
    for name, mode, delta in specs:
        if delta is None or abs(delta) < 1e-12:
            metrics = policy[mode]
        else:
            sweep = sweep_at(policy, mode, delta)
            metrics = dict(zip(["delta", "ACR", "BFR", "ADR", "BDR"], sweep))
        rows.append({
            "policy": name,
            "delta": "" if delta is None else delta,
            "ACR_percent": percent(metrics["ACR"]),
            "ADR_percent": percent(metrics["ADR"]),
            "BFR_percent": percent(metrics["BFR"]),
            "BDR_percent": percent(metrics["BDR"]),
        })
    write_csv("table5_enforcement_results.csv", rows)


def supplementary_tables():
    rows = []
    for ds, label in [("unsw", "UNSW-NB15"), ("ddos", "CICDDoS2019")]:
        base = result(ds, "W1")["macro_f1"]
        for window, tag in [(1, "W1"), (4, "W4"), (8, "W8"), (16, "full"), (32, "W32")]:
            score = result(ds, tag)["macro_f1"]
            rows.append({"dataset": label, "window": window, "macro_f1_percent": percent(score), "gain_over_W1_points": round(100 * (score - base), 6)})
    write_csv("figure5b_window_sensitivity.csv", rows)

    rows = []
    tags = [("ple", "HTTA final"), ("full", "linear tokens"), ("nodecay", "without decay bias"), ("nowce", "without class weights"), ("flat", "without feature groups"), ("W1", "without temporal level"), ("flatW1", "without groups and temporal level")]
    for ds, label in [("unsw", "UNSW-NB15"), ("ddos", "CICDDoS2019")]:
        for tag, ablation in tags:
            run = result(ds, tag)
            rows.append({"dataset": label, "configuration": ablation, "tag": tag, "macro_f1_percent": "" if run is None else percent(run["macro_f1"])})
    write_csv("figure5c_ablation.csv", rows)

    run = result("unsw", "ple")
    rows = []
    for stage, history in [(1, run["hist1"]), (2, run["hist2"])]:
        offset = 0 if stage == 1 else len(run["hist1"])
        for local_epoch, train_loss, validation_loss in history:
            rows.append({"stage": stage, "epoch": offset + int(local_epoch) + 1, "stage_epoch": int(local_epoch) + 1, "train_loss": train_loss, "validation_loss": validation_loss})
    write_csv("figure5a_training_curve.csv", rows)

    policy = read_json(R / "aabac_unsw_ple.json")
    rows = []
    for mode in ["static", "notrust", "full"]:
        for delta, acr, bfr, adr, bdr in policy["sweep"][mode]:
            rows.append({"policy": mode, "delta": delta, "ACR_percent": percent(acr), "ADR_percent": percent(adr), "BFR_percent": percent(bfr), "BDR_percent": percent(bdr)})
    rows.append({"policy": "argmax", "delta": "", "ACR_percent": percent(policy["argmax"]["ACR"]), "ADR_percent": percent(policy["argmax"]["ADR"]), "BFR_percent": percent(policy["argmax"]["BFR"]), "BDR_percent": percent(policy["argmax"]["BDR"])})
    write_csv("figure4_enforcement_tradeoff.csv", rows)

    robust = read_json(R / "robust_unsw.json")
    rows = [{"condition": condition, "HTTA_macro_f1_percent": percent(values["htta"]), "XGBoost_macro_f1_percent": percent(values["xgb"])} for condition, values in robust.items()]
    write_csv("robustness.csv", rows)

    sensitivity = read_json(R / "abac_sens_unsw.json")
    rows = []
    for entry in sensitivity:
        rows.append({"parameter": entry["param"], "value": entry["value"], **{metric + "_percent": percent(entry[metric]) for metric in ["ACR", "ADR", "BFR", "BDR"]}})
    write_csv("aabac_sensitivity.csv", rows)

    stats = read_json(R / "stats.json")
    rows = []
    ci_rows = []
    for ds, values in stats.items():
        ci_rows.append({"dataset": ds, "seeds": values["n_seeds"], "macro_f1_mean_percent": percent(values["macro_f1"][0]), "macro_f1_sd_points": percent(values["macro_f1"][1]), "bootstrap_ci95_low_percent": percent(values["macro_f1_ci95"][0]), "bootstrap_ci95_high_percent": percent(values["macro_f1_ci95"][1])})
        for baseline, test in values["mcnemar"].items():
            rows.append({"dataset": ds, "baseline": baseline, **test})
    write_csv("statistical_tests_mcnemar.csv", rows)
    write_csv("statistical_summary.csv", ci_rows)

    cross_rows = []
    classes = predio.meta("ddosx")["classes"]
    portmap = classes.index("Portmap")
    known_labels = [index for index in range(len(classes)) if index != portmap]
    for tag, name in [("ple", "HTTA"), ("pleW1", "HTTA W=1"), ("RF", "Random forest"), ("XGB", "XGBoost"), ("CNNBiLSTM", "CNN-BiLSTM")]:
        loaded = predio.load(f"ddosx_{tag}_s0_pred.npz", "ddosx")
        if loaded is None:
            continue
        _, predicted, true = loaded
        known = true != portmap
        cross_rows.append({
            "model": name,
            "known_class_accuracy_percent": percent(accuracy_score(true[known], predicted[known])),
            "known_class_macro_f1_percent": percent(f1_score(true[known], predicted[known], labels=known_labels, average="macro")),
            "unseen_portmap_detection_percent": percent((predicted[true == portmap] != 0).mean()),
            "benign_fpr_percent": percent((predicted[true == 0] != 0).mean()),
        })
    write_csv("cross_day_results.csv", cross_rows)

    per_class_rows = []
    for ds in ["unsw", "ddos", "ddosx"]:
        classes = predio.meta(ds)["classes"]
        for tag, model in [("ple", "HTTA"), ("XGB", "XGBoost"), ("CNNBiLSTM", "CNN-BiLSTM")]:
            run = result(ds, tag)
            if run is None:
                continue
            for label, score in zip(classes, run["per_class_f1"]):
                per_class_rows.append({"dataset": ds, "model": model, "class": label, "f1_percent": percent(score)})
    write_csv("per_class_f1.csv", per_class_rows)

    runtime_rows = []
    for ds in ["unsw", "ddos", "ddosx"]:
        for tag, model in [("ple", "HTTA"), ("full", "linear-token HTTA"), ("flat", "flat transformer")]:
            run = result(ds, tag)
            if run is None:
                continue
            runtime_rows.append({"dataset": ds, "model": model, "parameters": run.get("n_params", ""), "train_seconds": run.get("train_time", ""), "inference_ms_per_1000_flows": run.get("infer_ms_per_1k", "")})
    write_csv("runtime_and_model_size.csv", runtime_rows)


def main():
    static_tables()
    detection_table()
    enforcement_table()
    supplementary_tables()
    files = sorted(path.name for path in OUT.glob("*.csv"))
    try:
        source_results = R.resolve().relative_to(Path(config.ROOT).resolve()).as_posix()
    except ValueError:
        source_results = str(R)
    manifest = {"format": 1, "tables": files, "source_results": source_results}
    with (OUT / "manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print(f"wrote {len(files)} CSV files to {OUT}")


if __name__ == "__main__":
    main()
