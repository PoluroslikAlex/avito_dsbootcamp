import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker, Pool
from sklearn.model_selection import StratifiedKFold

import solve


def build_groups(rows, top, dataset=None):
    features, _, fragments, offsets = solve.build(rows) if dataset is None else dataset
    groups = []
    for index, (row, candidates) in enumerate(zip(rows, top, strict=True)):
        start, end = offsets[index:index + 2]
        by_fragment = {}
        for i in range(start, end):
            by_fragment.setdefault(fragments[i], []).append(features[i])
        group = []
        for position, (score, fragment) in enumerate(candidates):
            occurrences = by_fragment.get(fragment)
            if not occurrences:
                raise ValueError(f"{row['chat_id']}: exported price is absent from regex candidates")
            unit = occurrences[0][1]
            numeric = np.max([item[solve.CATEGORICAL_FEATURE_COUNT:] for item in occurrences], axis=0)
            log_score = math.log(max(score, 1e-9))
            models_scores = [score, top[index][0][0] - score, position, len(candidates),
                             end - start, len(occurrences)]
            group.append(([row["vertical"], unit, *models_scores, *numeric],
                          int(fragment == row.get("target")), log_score))
        groups.append(group)
    return groups


def accepted(row, candidates, thresholds):
    return bool(candidates and candidates[0][0] >= thresholds[row["vertical"]])


def fit(groups, indices):
    features, labels, baseline, group_ids = [], [], [], []
    for index in indices:
        group = groups[index]
        if len(group) < 2 or not any(label for _, label, _ in group):
            continue
        for feature, label, base in group:
            features.append(feature)
            labels.append(label)
            baseline.append(base)
            group_ids.append(int(index))
    pool = Pool(features, label=labels, group_id=group_ids,
                baseline=baseline, cat_features=[0, 1])
    model = CatBoostRanker(
        loss_function="PairLogit", iterations=200, depth=3, learning_rate=.04,
        l2_leaf_reg=12, random_seed=42, thread_count=6,
        allow_writing_files=False, verbose=False,
    )
    model.fit(pool)
    return model, len(set(group_ids))


def predict_positions(model, groups, indices):
    return predict_ensemble_positions([model], groups, indices)


def predict_ensemble_positions(models, groups, indices):
    features = [feature for index in indices for feature, _, _ in groups[index]]
    if not features:
        return []
    baseline = np.array([base for index in indices for _, _, base in groups[index]])
    pool = Pool(features, cat_features=[0, 1])
    residual = np.mean([model.predict(pool) for model in models], axis=0)
    scores = baseline + residual
    positions = []
    offset = 0
    for index in indices:
        size = len(groups[index])
        positions.append(int(np.argmax(scores[offset:offset + size])))
        offset += size
    return positions


def validation_splits(rows, n_splits=5):
    strata = [f"{row['vertical']}-{row['target'] != solve.NONE}" for row in rows]
    split = StratifiedKFold(n_splits, shuffle=True, random_state=42)
    return split.split(rows, strata)


def accepted_folds(rows, top, splits=None):
    if splits is None:
        splits = validation_splits(rows)
    raw = [candidates[0] if candidates else (0.0, solve.NONE) for candidates in top]
    for number, (train, validation) in enumerate(splits, 1):
        _, thresholds = solve.tune([rows[i] for i in train], [raw[i] for i in train])
        train_accepted = [i for i in train if accepted(rows[i], top[i], thresholds)]
        valid_accepted = [i for i in validation if accepted(rows[i], top[i], thresholds)]
        yield number, train_accepted, valid_accepted


def validate(rows, top, groups, splits=None, verbose=True):
    baseline = [(0.0, solve.NONE)] * len(rows)
    reranked = list(baseline)
    for number, train_accepted, valid_accepted in accepted_folds(rows, top, splits):
        model, training_groups = fit(groups, train_accepted)
        shortlist = []
        for index in valid_accepted:
            baseline[index] = reranked[index] = (1.0, top[index][0][1])
            if len(top[index]) > 1:
                shortlist.append(index)
        positions = predict_positions(model, groups, shortlist)
        for index, position in zip(shortlist, positions, strict=True):
            reranked[index] = (1.0, top[index][position][1])
        if verbose:
            print(f"Fold {number}: fit={training_groups} groups, "
                  f"re-ranked={len(shortlist)} accepted chats", flush=True)
    return baseline, reranked


def log_odds(p):
    p = min(max(p, 1e-8), 1 - 1e-8)
    return math.log(p / (1 - p))


def build_joint_groups(rows, top, groups, details, thresholds):
    joint = []
    for row, candidates, group in zip(rows, top, groups, strict=True):
        if not candidates:
            joint.append([])
            continue
        score, fragment, none, runner_up = details[row["chat_id"]]
        if fragment != candidates[0][1] or abs(score - candidates[0][0]) > 1e-6:
            raise ValueError(f"{row['chat_id']}: scores and ranks come from different predictions")
        global_scores = [score, none, runner_up, score - none]
        enriched = [(feature + [0, *global_scores], label, base)
                    for feature, label, base in group]
        cutoff = thresholds[row["vertical"]]
        # With zero residual, the NONE option reproduces the previous acceptance rule.
        none_base = group[0][2] - (log_odds(score) - log_odds(cutoff))
        enriched.append((group[0][0] + [1, *global_scores],
                         int(row.get("target") == solve.NONE), none_base))
        joint.append(enriched)
    return joint


def choose_joint(model, top, groups, indices):
    selected = [index for index in indices if groups[index]]
    positions = predict_positions(model, groups, selected)
    return {
        index: ((1.0, top[index][position][1]) if position < len(top[index])
                else (0.0, solve.NONE))
        for index, position in zip(selected, positions, strict=True)
    }


def validate_joint(rows, top, groups, details):
    strata = [f"{row['vertical']}-{row['target'] != solve.NONE}" for row in rows]
    split = StratifiedKFold(5, shuffle=True, random_state=42)
    raw = [candidates[0] if candidates else (0.0, solve.NONE) for candidates in top]
    results = [(0.0, solve.NONE)] * len(rows)
    for number, (train, validation) in enumerate(split.split(rows, strata), 1):
        _, thresholds = solve.tune([rows[i] for i in train], [raw[i] for i in train])
        joint = build_joint_groups(rows, top, groups, details, thresholds)
        model, training_groups = fit(joint, train)
        predictions = choose_joint(model, top, joint, validation)
        for index, prediction in predictions.items():
            results[index] = prediction
        print(f"Joint fold {number}: fit={training_groups} groups", flush=True)
    return results


def report_joint(rows, baseline, joint):
    solve.report("Joint top-3 and NONE reranker",
                 solve.evaluate(rows, joint, dict.fromkeys(solve.VERTICALS, .5)))
    for vertical in ("All", *solve.VERTICALS):
        recovered = suppressed = new_false = missed = exact = prices = 0
        for row, before, after in zip(rows, baseline, joint, strict=True):
            if vertical != "All" and row["vertical"] != vertical:
                continue
            target, original, new = row["target"], before[1], after[1]
            exact += target != solve.NONE and target == new
            prices += new != solve.NONE
            recovered += original == solve.NONE and target != solve.NONE and new == target
            suppressed += target == solve.NONE and original != solve.NONE and new == solve.NONE
            new_false += target == solve.NONE and original == solve.NONE and new != solve.NONE
            missed += target != solve.NONE and original == target and new == solve.NONE
        print(f"{vertical}: exact={exact}, prices={prices}, recovered_from_NONE={recovered}, "
              f"removed_false_price={suppressed}, new_false_price={new_false}, "
              f"correct_sent_to_NONE={missed}", flush=True)


def report(rows, top, baseline, reranked):
    thresholds = dict.fromkeys(solve.VERTICALS, .5)
    solve.report("Fixed acceptance + RuBERT", solve.evaluate(rows, baseline, thresholds))
    solve.report("Fixed acceptance + top-3 reranker", solve.evaluate(rows, reranked, thresholds))
    for vertical in ("All", *solve.VERTICALS):
        positive = exact_top1 = exact_top3 = recoverable = fixed = spoiled = switches = 0
        for row, candidates, before, after in zip(rows, top, baseline, reranked, strict=True):
            if vertical != "All" and row["vertical"] != vertical:
                continue
            target = row["target"]
            original, new = before[1], after[1]
            if (original == solve.NONE) != (new == solve.NONE):
                raise ValueError("Reranking changed the price acceptance decision")
            first = candidates[0][1] if candidates else solve.NONE
            in_top3 = any(fragment == target for _, fragment in candidates)
            switches += original != new
            if target == solve.NONE:
                continue
            positive += 1
            exact_top1 += first == target
            exact_top3 += in_top3
            recoverable += original not in (solve.NONE, target) and in_top3
            fixed += original != target and new == target
            spoiled += original == target and new != target
        print(f"{vertical}: top1={exact_top1}/{positive}, top3={exact_top3}/{positive}, "
              f"recoverable={recoverable}, switches={switches}, fixed={fixed}, spoiled={spoiled}",
              flush=True)


def read_top(path, rows):
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved.keys() != {row["chat_id"] for row in rows}:
        raise ValueError(f"{path}: top candidates must cover every chat ID")
    return [saved[row["chat_id"]] for row in rows]


def predict_reranked_test(rows, top, groups, test, test_top, original=None):
    raw = [candidates[0] if candidates else (0.0, solve.NONE) for candidates in top]
    _, thresholds = solve.tune(rows, raw)
    train = [i for i in range(len(rows)) if accepted(rows[i], top[i], thresholds)]
    model, _ = fit(groups, train)
    test_groups = build_groups(test, test_top)
    if original is None:
        original = {
            row["chat_id"]: top[0][1] if accepted(row, top, thresholds) else solve.NONE
            for row, top in zip(test, test_top, strict=True)
        }

    predictions = [(0.0, solve.NONE)] * len(test)
    shortlist = []
    for i, row in enumerate(test):
        target = original[row["chat_id"]]
        if target != solve.NONE:
            if not test_top[i] or test_top[i][0][1] != target:
                raise ValueError(f"{row['chat_id']}: top test candidate differs from the base answer")
            predictions[i] = (1.0, target)
            if len(test_top[i]) > 1:
                shortlist.append(i)
    for i, position in zip(shortlist, predict_positions(model, test_groups, shortlist), strict=True):
        predictions[i] = (1.0, test_top[i][position][1])
    changed = sum(row[1] != original[test[i]["chat_id"]] for i, row in enumerate(predictions))
    return predictions, changed


def write_test(args, rows, top, groups):
    test = solve.read_dialogs(args.data / "test.csv")
    test_top = read_top(args.test_top, test)
    original = None
    if args.base_answer is not None:
        with args.base_answer.open(encoding="utf-8-sig", newline="") as file:
            submitted = list(csv.DictReader(file))
        original = {row["chat_id"]: row["target_price"] for row in submitted}
        if len(original) != len(submitted) or original.keys() != {row["chat_id"] for row in test}:
            raise ValueError("The base answer must cover every test chat ID exactly once")
    predictions, changed = predict_reranked_test(rows, top, groups, test, test_top, original)
    solve.write_predictions(test, predictions, dict.fromkeys(solve.VERTICALS, .5), args.output)
    print(f"Test price fragments changed: {changed}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов"))
    parser.add_argument("--top", type=Path, default=Path(".tools/bert-experiment/val-top3.json"))
    parser.add_argument("--score-details", type=Path,
                        help="Also evaluate joint ranking with saved NONE probabilities")
    parser.add_argument("--test-top", type=Path)
    parser.add_argument("--base-answer", type=Path,
                        help="Use acceptance decisions from an existing RuBERT submission")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.test_top) != bool(args.output):
        parser.error("--test-top and --output must be provided together")
    csv.field_size_limit(2**30)
    rows = solve.read_dialogs(args.data / "val.csv")
    top = read_top(args.top, rows)
    groups = build_groups(rows, top)
    baseline, reranked = validate(rows, top, groups)
    report(rows, top, baseline, reranked)
    if args.score_details:
        details = json.loads(args.score_details.read_text(encoding="utf-8"))
        if details.keys() != {row["chat_id"] for row in rows}:
            raise ValueError("Score details must cover every validation chat ID")
        joint = validate_joint(rows, top, groups, details)
        report_joint(rows, reranked, joint)
    if args.output:
        write_test(args, rows, top, groups)


if __name__ == "__main__":
    main()
