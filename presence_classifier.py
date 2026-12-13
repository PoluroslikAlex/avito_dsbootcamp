"""CPU presence classifier trained on separate calibration chats in each OOF fold."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import dialogue_hybrid as hybrid
import reranker_experiment as ranker
import services_pipeline as services
import solve
import validate_oof as oof


def fingerprint(train, held):
    digest = hashlib.sha256()
    for module in (hybrid, services, solve):
        digest.update(Path(module.__file__).read_bytes())
    for rows in (train, held):
        digest.update(str(len(rows)).encode())
        for row in rows:
            values = [row.get(k) for k in ("chat_id", "vertical", "payload", "target")]
            digest.update(json.dumps(values, ensure_ascii=False).encode())
    return digest.hexdigest()


def candidate_scores(train, held_rows, path):
    key = fingerprint(train, held_rows)
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if cache["key"].item() == key:
                return cache["scores"], cache["base"], cache["specialist"]
    held = hybrid.Examples(held_rows)
    scores, base = hybrid.fit_stack(hybrid.Examples(train), held, return_base=True)
    local_train = services.service_data(services.services(train))
    local_held = services.service_data(services.services(held_rows))
    specialist = hybrid.fit_stack(local_train, local_held)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, key=key, scores=scores, base=base, specialist=specialist)
    temp.replace(path)
    return scores, base, specialist


def prepare_folds(rows, folder, requested):
    for fold, train, calibration, valid in oof.partitions(rows, oof.group_ids(rows)):
        if fold not in requested:
            continue
        print(f"Scoring fold {fold}", flush=True)
        train_rows = [rows[i] for i in train]
        held_rows = [rows[i] for i in np.concatenate((calibration, valid))]
        candidate_scores(train_rows, held_rows, folder / f"scores-{fold}.npz")
        print(f"Fold {fold} probabilities saved", flush=True)

METHODS = ("cascade", "filter", "services_gate", "presence")
# Scores are calibrated as P(any buyer offer). The filter only vetoes weak
# predictions. The two-sided gate can also recover offers below the old threshold.
VETO = .30
ACCEPT = .45


def context_signals(row, feature, fragment):
    messages = json.loads(row["payload"])
    numbers = feature[solve.CATEGORICAL_FEATURE_COUNT:]
    position, start = numbers[4], numbers[9]
    body = (messages[position].get("text") or "").lower()
    left, right = body[:start], body[start + len(fragment):]
    seller_before = [m.get("text") or "" for m in messages[:position] if m["side"]]
    seller_after = [m.get("text") or "" for m in messages[position + 1:] if m["side"]]
    previous = " ".join(seller_before[-2:]).lower()[-240:]
    reply = " ".join(seller_after[:2]).lower()[:240]
    nearby = left[-60:] + " @ " + right[:60]
    return [
        np.log1p(len(messages)), position / len(messages),
        services.PRICE_QUESTION.search(previous) is not None,
        services.DEAL_REPLY.search(reply) is not None,
        services.BUDGET.search(body) is not None,
        services.RATE.match(right) is not None,
        services.TARIFF.search(nearby) is not None,
        services.QUANTITY.match(right) is not None,
        hybrid.OFFER.search(nearby) is not None,
        hybrid.QUOTED.search(nearby) is not None,
        hybrid.RISK.search(nearby) is not None,
    ]


def presence_features(data, scores, base, top, local):
    indices, features = [], []
    for i, group in enumerate(data.groups()):
        if not top[i]:
            continue
        indices.append(i)
        row = data.rows[i]
        best, fragment = top[i][0]
        second = top[i][1][0] if len(top[i]) > 1 else 0.
        support = sum(p for p, _ in top[i])
        available = [j for j in group if not data.blocked[j]]
        matches = [j for j in available if data.fragments[j] == fragment]
        chosen = max(matches, key=scores.__getitem__)
        candidate_text, numeric, chat = base[chosen]
        peaks = base[available, :2].max(axis=0)
        winner_scores = base[matches, :2].max(axis=0)
        local_peak, local_text = local[i][0] if local[i] else (0., solve.NONE)
        is_service = row["vertical"] == services.SERVICE
        features.append([
            *(row["vertical"] == v for v in solve.VERTICALS),
            best, second, best - second, support, np.log1p(len(available)),
            *logit(np.clip([best, min(1., support), chat], .001, .999)),
            candidate_text, numeric, chat, *peaks, *(peaks - winner_scores),
            *(peaks == winner_scores),
            local_peak - best if is_service else 0., is_service and local_text != fragment,
            *context_signals(row, data.features[chosen], fragment),
        ])
    return np.asarray(indices), np.asarray(features, dtype=float)


def fit_presence(data, split, scores, base, top, local):
    # No extractor scores are in-sample. The calibrator sees only the inner holdout.
    indices, features = presence_features(data, scores, base, top, local)
    fit = indices < split
    scaler = StandardScaler()
    train_x = scaler.fit_transform(features[fit])
    valid_x = scaler.transform(features[~fit])
    gate = LogisticRegression(alpha=20., solver="lbfgs", max_iter=500)
    gate.fit(train_x, data.chat_labels[indices[fit]])
    probabilities = np.zeros(len(data.rows) - split)
    probabilities[indices[~fit] - split] = gate.predict_proba(valid_x)[:, 1]
    return probabilities


def candidate_choices(calibration, valid, data, top):
    split = len(calibration)
    raw = [items[0] if items else (0., solve.NONE) for items in top[:split]]
    _, thresholds = solve.tune(calibration, raw)
    fit = [i for i, row in enumerate(calibration) if ranker.accepted(row, top[i], thresholds)]
    cal_groups = ranker.build_groups(calibration, top[:split], hybrid.subset(data, 0, split))
    model, _ = ranker.fit(cal_groups, fit)
    common = top[split:]
    valid_groups = ranker.build_groups(valid, common, hybrid.subset(data, split, len(data.rows)))
    multi = [i for i, items in enumerate(common) if len(items) > 1]
    positions = ranker.predict_positions(model, valid_groups, multi)
    choices = [items[0][1] if items else solve.NONE for items in common]
    for i, pos in zip(multi, positions, strict=True):
        choices[i] = common[i][pos][1]
    return choices, thresholds


def predict(calibration, valid, cached):
    scores, base, specialist = cached
    held = hybrid.Examples(calibration + valid)
    top = hybrid.top_candidates(held, scores)
    service_data = hybrid.Examples(services.services(held.rows))
    local = services.replace_services(held.rows, top, hybrid.top_candidates(service_data, specialist))
    split = len(calibration)
    proba = fit_presence(held, split, scores, base, top, local)
    choices, thresholds = candidate_choices(calibration, valid, held, top)
    common = top[split:]
    initial = [(1., choices[i]) if ranker.accepted(row, common[i], thresholds)
               else (0., solve.NONE) for i, row in enumerate(valid)]
    baseline = services.service_branch(valid, hybrid.repair(valid, initial), common, local[split:])
    records = []
    for i, (row, (_, old)) in enumerate(zip(valid, baseline, strict=True)):
        probability = float(proba[i])
        # Only the acceptance decision changes. Preserve any boundary repairs.
        filtered = old if probability >= VETO or not common[i] else solve.NONE
        gated = old
        if common[i]:
            if probability < ACCEPT:
                gated = solve.NONE
            elif old == solve.NONE:
                gated = hybrid.refine(row, choices[i])
                if row["vertical"] == services.SERVICE:
                    gated = services.service_decision(row, gated)
        records.append({
            "cascade": old, "filter": filtered, "presence": gated,
            "services_gate": gated if row["vertical"] == services.SERVICE else old,
            "presence_probability": round(probability, 7) if common[i] else "",
            "top_score": common[i][0][0] if common[i] else "",
            "candidate": choices[i],
        })
    return records

def validate_prices(rows, predictions):
    for row, answers in zip(rows, predictions, strict=True):
        buyers = [m.get("text") or "" for m in json.loads(row["payload"]) if not m["side"]]
        for key in METHODS:
            price = answers[key]
            if not price or (price != solve.NONE and not any(price in text for text in buyers)):
                raise ValueError(f"{row['chat_id']}: invalid price from {key}")


def compare(records, key):
    old = [(float(r["cascade"] != solve.NONE), r["cascade"]) for r in records]
    new = [(float(r[key] != solve.NONE), r[key]) for r in records]
    changed = [r for r in records if r["cascade"] != r[key]]
    return {
        "changed": len(changed),
        "corrected": sum(r[key] == r["target"] for r in changed),
        "spoiled": sum(r["cascade"] == r["target"] for r in changed),
        "macro_delta_95": hybrid.paired_interval(records, old, new),
    }


def evaluate(rows, folder):
    groups = oof.group_ids(rows)
    records = [None] * len(rows)
    folds = []
    for fold, train, calibration, valid in oof.partitions(rows, groups):
        train_rows = [rows[i] for i in train]
        cal_rows = [rows[i] for i in calibration]
        valid_rows = [rows[i] for i in valid]
        cached = candidate_scores(train_rows, cal_rows + valid_rows, folder / f"scores-{fold}.npz")
        predictions = predict(cal_rows, valid_rows, cached)
        validate_prices(valid_rows, predictions)
        for i, answers in zip(valid, predictions, strict=True):
            if records[i] is not None:
                raise ValueError("Duplicate OOF row")
            row = rows[i]
            records[i] = dict(source=row["source"], source_row=row["source_row"], fold=fold,
                              chat_id=row["chat_id"], vertical=row["vertical"], target=row["target"],
                              **answers)
        part = [records[i] for i in valid]
        scores = {key: oof.metrics(part, key) for key in METHODS}
        folds.append({"fold": fold, "scores": scores})
        print(f"Fold {fold}", {key: round(scores[key]["macro_f1"], 5) for key in METHODS}, flush=True)
    if any(record is None for record in records):
        raise ValueError("Incomplete OOF coverage")
    unique = [records[i] for i in oof.clean_indices(rows, groups, range(len(rows)))]
    scores = {key: oof.metrics(records, key) for key in METHODS}
    summary = {
        "rows": len(rows), "thresholds": {"veto": VETO, "accept": ACCEPT}, "scores": scores,
        "unique_consistent": {key: oof.metrics(unique, key) for key in METHODS},
        "paired_unique": {key: compare(unique, key) for key in METHODS if key != "cascade"},
        "folds": folds,
    }
    for key in METHODS:
        solve.report(key, scores[key]["verticals"])
        print(scores[key]["counts"][services.SERVICE], flush=True)
    with (folder / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (folder / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def export(data, folder, method, output):
    calibration = solve.read_dialogs(data / "val.csv")
    test = solve.read_dialogs(data / "test.csv")
    train = hybrid.training_data(data, calibration, test).rows
    cached = candidate_scores(train, calibration + test, folder / "test-scores.npz")
    predictions = predict(calibration, test, cached)
    validate_prices(test, predictions)
    ranked = [(float(record[method] != solve.NONE), record[method]) for record in predictions]
    solve.write_predictions(test, ranked, hybrid.DECISION, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов"))
    parser.add_argument("--work-dir", type=Path, default=Path(".tools/presence"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", nargs="+", type=int, choices=range(1, oof.FOLDS + 1),
                      help="Cache selected folds without running evaluation")
    mode.add_argument("--submit", choices=METHODS[1:], help="Train on train, calibrate on val and predict test")
    parser.add_argument("--output", type=Path, default=Path("answer_presence.csv"))
    args = parser.parse_args()
    args.work_dir.mkdir(exist_ok=True, parents=True)
    csv.field_size_limit(2**30)
    if args.submit:
        if args.output.exists():
            parser.error("Choose a new --output path to preserve existing submissions")
        export(args.data, args.work_dir, args.submit, args.output)
        return
    rows = oof.read_rows(args.data)
    if args.prepare:
        prepare_folds(rows, args.work_dir, args.prepare)
    else:
        evaluate(rows, args.work_dir)


if __name__ == "__main__":
    main()





