"""Grouped outer OOF for the general dialogue hybrid and its Services branch."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import dialogue_hybrid as hybrid
import services_pipeline as services
import solve


METHODS = ("baseline", "agreement_only", "rules_only", "cascade")
FOLDS = 5


def read_rows(data):
    rows = []
    for source in ("train", "val"):
        for number, row in enumerate(solve.read_dialogs(data / f"{source}.csv"), 1):
            rows.append(dict(row, source=source, source_row=number))
    return rows


def group_ids(rows):
    by_content = {}
    by_id = {}
    groups = []
    for row in rows:
        key = tuple((msg["side"], (msg.get("text") or "").strip())
                    for msg in json.loads(row["payload"]))
        group = by_content.setdefault(key, len(by_content))
        if by_id.setdefault(row["chat_id"], group) != group:
            raise ValueError("Same chat_id refers to different conversations")
        groups.append(group)
    return np.asarray(groups)


def clean_indices(rows, groups, indices):
    labels = defaultdict(set)
    first = {}
    for i in indices:
        labels[groups[i]].add(rows[i]["target"])
        first.setdefault(groups[i], i)
    return np.array([i for group, i in first.items() if len(labels[group]) == 1])


def stratified(rows, groups, indices, seed):
    strata = [(rows[i]["vertical"] + str(rows[i]["target"] != solve.NONE)) for i in indices]
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    for fit, valid in splitter.split(indices, strata, groups[indices]):
        yield indices[fit], indices[valid]


def partitions(rows, groups):
    for fold, (fit, valid) in enumerate(stratified(rows, groups, np.arange(len(rows)), 42), 1):
        # Keep the calibration set separate from every stage of training the stack.
        unique = clean_indices(rows, groups, fit)
        train, calibration = next(stratified(rows, groups, unique, 42 + fold))
        if np.intersect1d(groups[fit], groups[valid]).size or np.intersect1d(
                groups[train], groups[calibration]).size:
            raise ValueError("Overlapping folds")
        yield fold, train, calibration, valid


def fit_fold(train, calibration, valid):
    held = hybrid.Examples(calibration + valid)
    scores = hybrid.fit_stack(hybrid.Examples(train), held)
    top = hybrid.top_candidates(held, scores)
    baseline, thresholds = hybrid.predict(calibration, valid, held, top, "reranker_rules")
    common = top[len(calibration):]
    specialist_train = services.service_data(services.services(train))
    specialist_valid = services.service_data(services.services(valid))
    local_scores = hybrid.fit_stack(specialist_train, specialist_valid)
    local = services.replace_services(valid, common, hybrid.top_candidates(specialist_valid, local_scores))
    predictions = {
        "baseline": baseline,
        "agreement_only": services.service_branch(valid, baseline, common, local, rules=False),
        "rules_only": services.service_branch(valid, baseline, common, local, agreement=False),
        "cascade": services.service_branch(valid, baseline, common, local),
    }
    return predictions, thresholds


def write_fold(folder, number, train, calibration, valid, predictions, thresholds):
    records = []
    for i, row in enumerate(valid):
        answers = {key: predictions[key][i][1] for key in METHODS}
        if row["vertical"] != services.SERVICE and len(set(answers.values())) != 1:
            raise ValueError("Services branch affected another vertical")
        records.append(dict(source=row["source"], source_row=row["source_row"], fold=number,
                            chat_id=row["chat_id"], vertical=row["vertical"], target=row["target"],
                            **answers))
    result = {"fold": number, "train": len(train), "calibration": len(calibration),
              "valid": len(valid), "thresholds": thresholds, "records": records}
    temp = folder / f"fold-{number}.tmp"
    temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    temp.replace(folder / f"fold-{number}.json")
    for key in ("baseline", "cascade"):
        solve.report(f"Fold {number} {key}", solve.evaluate(valid, predictions[key], hybrid.DECISION))


def run_folds(rows, groups, folder, requested):
    for number, train, calibration, valid in partitions(rows, groups):
        if number not in requested:
            continue
        train_rows = [rows[i] for i in train]
        calibration_rows = [rows[i] for i in calibration]
        valid_rows = [rows[i] for i in valid]
        print(f"Fold {number}: train={len(train)}, calibration={len(calibration)}, "
              f"held out={len(valid)}", flush=True)
        predictions, thresholds = fit_fold(train_rows, calibration_rows, valid_rows)
        write_fold(folder, number, train_rows, calibration_rows, valid_rows, predictions, thresholds)

def metrics(records, method):
    counts = {v: Counter(predicted=0, positives=0, exact=0, missed=0, false_price=0, wrong_fragment=0)
              for v in solve.VERTICALS}
    for record in records:
        target = record["target"]
        price = record[method]
        stats = counts[record["vertical"]]
        stats["predicted"] += price != solve.NONE
        stats["positives"] += target != solve.NONE
        if target != price:
            if target == solve.NONE:
                stats["false_price"] += 1
            elif price == solve.NONE:
                stats["missed"] += 1
            else:
                stats["wrong_fragment"] += 1
        elif price != solve.NONE:
            stats["exact"] += 1
    scores = {}
    for vertical, stats in counts.items():
        total = stats["predicted"] + stats["positives"]
        scores[vertical] = 2 * stats["exact"] / total if total else 0.
    return {"macro_f1": sum(scores.values()) / len(scores), "verticals": scores, "counts": counts}


def paired_changes(records):
    baseline = [(float(r["baseline"] != solve.NONE), r["baseline"]) for r in records]
    cascade = [(float(r["cascade"] != solve.NONE), r["cascade"]) for r in records]
    changed = [r for r in records if r["baseline"] != r["cascade"]]
    if any(r["vertical"] != services.SERVICE for r in changed):
        raise ValueError("Unexpected change outside Services")
    # Only Services contributes to the difference, with 1/4 of the macro weight.
    interval = hybrid.paired_interval(records, baseline, cascade)
    return {
        "changed": len(changed),
        "corrected": sum(r["cascade"] == r["target"] for r in changed),
        "spoiled": sum(r["baseline"] == r["target"] for r in changed),
        "services_f1_delta_95": [x * len(solve.VERTICALS) for x in interval],
        "macro_f1_delta_95": interval,
    }


def collect(rows, groups, folder):
    records = [None] * len(rows)
    folds = []
    for number, train, calibration, valid in partitions(rows, groups):
        result = json.loads((folder / f"fold-{number}.json").read_text(encoding="utf-8"))
        predictions = result.pop("records")
        if (result["fold"], result["train"], result["calibration"], result["valid"]) != (
                number, len(train), len(calibration), len(valid)):
            raise ValueError(f"Incorrect split metadata for fold {number}")
        for i, record in zip(valid, predictions, strict=True):
            row = rows[i]
            if (record["fold"] != number or records[i] is not None
                    or any(record[key] != row[key] for key in ("chat_id", "source", "source_row", "vertical", "target"))):
                raise ValueError(f"Misaligned OOF prediction at {i}")
            buyers = [m.get("text") or "" for m in json.loads(row["payload"]) if not m["side"]]
            for key in METHODS:
                price = record[key]
                if not price or (price != solve.NONE and not any(price in text for text in buyers)):
                    raise ValueError(f"Invalid source fragment at {i}: {key}")
            records[i] = record
        result["scores"] = {key: metrics(predictions, key) for key in METHODS}
        folds.append(result)
    if any(record is None for record in records):
        raise ValueError("Incomplete OOF coverage")
    return records, folds


def summarize(rows, groups, folder):
    records, folds = collect(rows, groups, folder)
    unique = clean_indices(rows, groups, range(len(rows)))
    clean = [records[i] for i in unique]
    subsets = {"all": records, "unique_consistent": clean,
               "train": [r for r in records if r["source"] == "train"],
               "val": [r for r in records if r["source"] == "val"]}
    summary = {
        "rows": len(rows), "groups": len(set(groups)), "unique_consistent": len(unique),
        "scores": {name: {key: metrics(items, key) for key in METHODS} for name, items in subsets.items()},
        "paired_unique": paired_changes(clean), "folds": folds,
    }
    for name in subsets:
        for key in METHODS:
            solve.report(f"{name} {key}", summary["scores"][name][key]["verticals"])
    print("Paired changes on unique Services dialogs", summary["paired_unique"])
    for basename, items in (("predictions", records), ("services_changes", [
            r for r in records if r["baseline"] != r["cascade"]])):
        with (folder / f"{basename}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(items)
    (folder / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов"))
    parser.add_argument("--output-dir", type=Path, default=Path(".tools/oof"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--folds", nargs="+", type=int, choices=range(1, FOLDS + 1),
                      help="Run selected folds only, then use --summarize when all folds finish")
    mode.add_argument("--summarize", action="store_true", help="Collect completed folds")
    args = parser.parse_args()
    csv.field_size_limit(2**30)
    rows = read_rows(args.data)
    groups = group_ids(rows)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    if not args.summarize:
        run_folds(rows, groups, args.output_dir, args.folds or range(1, FOLDS + 1))
    if args.folds is None:
        summarize(rows, groups, args.output_dir)


if __name__ == "__main__":
    main()



