"""Assemble the vertical submission and the mean of five test-time ensembles."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

import dialogue_hybrid as hybrid
import ensemble_cpu as ensemble
import reranker_experiment as ranker
import services_pipeline as services
import solve
import validate_oof as oof


def fold_scores(args, requested):
    rows, test = ensemble.read_data(args.data)
    contexts = ensemble.context_vectors(rows + test, args.work_dir, args.encoder)
    test_indices = np.arange(len(rows), len(rows) + len(test))
    for fold, train, calibration, _ in ensemble.splits(rows, test, requested):
        name = f"fold-test-{fold}"
        print(f"Preparing {name}", flush=True)
        combined = np.concatenate((calibration, test_indices))
        held_rows = [rows[i] for i in calibration] + test
        held, scores, specialist = ensemble.model_scores(
            [rows[i] for i in train], held_rows, contexts, train, combined,
            name, args.work_dir, args.cache,
        )
        yield fold, len(calibration), held, scores, specialist


def vertical_predictions(test, first, second):
    # Source choice uses the user-reported category scores on Stepik.
    earlier = services.read_submission(test, first)
    full = services.read_submission(test, second)
    return [a if row["vertical"] in ("Goods", "Services") else b
            for row, a, b in zip(test, earlier, full, strict=True)]


def final_predictions(test):
    folds = services.read_submission(test, Path("answer_folds.csv"))
    realty = Path("answer_ensemble_full.csv")
    if not realty.exists():
        realty = Path("answer_vertical.csv")
    sources = {
        "Goods": services.read_submission(test, Path("answer_presence.csv")),
        "Realty": services.read_submission(test, realty),
        "Services": folds,
        "Transport": folds,
    }
    return [sources[row["vertical"]][i] for i, row in enumerate(test)]


def write_submission(test, predictions, output):
    for row, (_, price) in zip(test, predictions, strict=True):
        ensemble.check_answers(row, {"submission": price})
    solve.write_predictions(test, predictions, hybrid.DECISION, output)
    counts = {v: sum(row["vertical"] == v and prediction[1] != solve.NONE
                     for row, prediction in zip(test, predictions, strict=True))
              for v in solve.VERTICALS}
    print("Predicted prices", counts, flush=True)


def fit_reranker(held, split, probabilities):
    rows = held.rows[:split]
    top = hybrid.top_candidates(held, probabilities)[:split]
    best = [items[0] if items else (0., solve.NONE) for items in top]
    _, thresholds = solve.tune(rows, best)
    groups = ranker.build_groups(rows, top, hybrid.subset(held, 0, split))
    accepted = [i for i, row in enumerate(rows) if ranker.accepted(row, top[i], thresholds)]
    model, _ = ranker.fit(groups, accepted)
    return model, thresholds


def aligned_scores(reference, held, split, probabilities):
    start = held.offsets[split]
    if (reference.rows != held.rows[split:] or reference.fragments != held.fragments[start:]
            or reference.offsets != [pos - start for pos in held.offsets[split:]]):
        raise ValueError("Test candidate order differs across folds")
    scores = probabilities[start:]
    if scores.shape != (len(reference.fragments),) or not np.isfinite(scores).all():
        raise ValueError("Missing or invalid candidate scores")
    return scores


def rank_test(data, common, models, thresholds):
    groups = ranker.build_groups(data.rows, common, hybrid.subset(data, 0, len(data.rows)))
    predictions = [(0., solve.NONE)] * len(common)
    multi = []
    for i, (row, items) in enumerate(zip(data.rows, common, strict=True)):
        if ranker.accepted(row, items, thresholds):
            predictions[i] = (1., items[0][1])
            if len(items) > 1:
                multi.append(i)
    positions = ranker.predict_ensemble_positions(models, groups, multi)
    for i, pos in zip(multi, positions, strict=True):
        predictions[i] = (1., common[i][pos][1])
    return hybrid.repair(data.rows, predictions)


def fold_predictions(args, test):
    data = hybrid.Examples(test)
    local_data = hybrid.Examples(services.services(test))
    models, common_scores, local_scores = [], [], []
    fold_thresholds = {}
    for fold, split, held, scores, specialist in fold_scores(args, range(1, oof.FOLDS + 1)):
        probs = ensemble.stack_probabilities(held, scores, split)
        model, thresholds = fit_reranker(held, split, probs)
        models.append(model)
        fold_thresholds[fold] = thresholds
        common_scores.append(aligned_scores(data, held, split, probs))
        local = hybrid.Examples(services.services(held.rows))
        local_split = len(services.services(held.rows[:split]))
        local_scores.append(aligned_scores(local_data, local, local_split, specialist))
        print(f"Fold {fold} thresholds", thresholds, flush=True)

    if len(fold_thresholds) != oof.FOLDS:
        raise ValueError("Incomplete set of test folds")
    medians = {v: median(t[v] for t in fold_thresholds.values()) for v in solve.VERTICALS}
    # Average each occurrence before deduplicating repeated fragments and taking the top three.
    common = hybrid.top_candidates(data, np.mean(common_scores, axis=0))
    local_top = hybrid.top_candidates(local_data, np.mean(local_scores, axis=0))
    local = services.replace_services(test, common, local_top)
    ranked = rank_test(data, common, models, medians)
    final = services.service_branch(test, ranked, common, local)
    report = {"fold_thresholds": fold_thresholds, "median_thresholds": medians,
              "test_rows": len(test), "candidates": len(data.fragments)}
    (args.work_dir / "fold-average.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Median thresholds", medians, flush=True)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов"))
    parser.add_argument("--work-dir", type=Path, default=Path(".tools/ensemble"))
    parser.add_argument("--cache", type=Path, default=Path(".tools/presence"))
    parser.add_argument("--encoder", type=Path, default=Path(".tools/rubert-tiny2"))
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--vertical", action="store_true", help="Combine two submissions by vertical")
    mode.add_argument("--final", action="store_true", help="Combine the best reported Stepik scores by vertical")
    mode.add_argument("--prepare", type=int, nargs="+", choices=range(1, oof.FOLDS + 1),
                      help="Cache test predictions for the requested folds")
    args = parser.parse_args()
    csv.field_size_limit(2**30)
    args.work_dir.mkdir(exist_ok=True, parents=True)
    args.cache.mkdir(exist_ok=True, parents=True)
    if args.prepare:
        for fold, *_ in fold_scores(args, args.prepare):
            print(f"Saved fold {fold}", flush=True)
        return
    default_name = "answer_vertical.csv" if args.vertical else "answer_folds.csv"
    output = args.output or Path("answer_final.csv" if args.final else default_name)
    if output.exists():
        parser.error("Choose a new --output path to preserve existing submissions")
    test = solve.read_dialogs(args.data / "test.csv")
    if args.final:
        predictions = final_predictions(test)
    elif args.vertical:
        predictions = vertical_predictions(test, Path("answer_services.csv"), Path("answer_ensemble_full.csv"))
    else:
        predictions = fold_predictions(args, test)
    write_submission(test, predictions, output)


if __name__ == "__main__":
    main()

