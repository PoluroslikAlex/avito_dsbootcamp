"""Grouped OOF evaluation and test inference for the CPU price ensemble."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import dialogue_hybrid as hybrid
import presence_classifier as presence
import services_pipeline as services
import solve
import validate_oof as oof


def encode_contexts(contexts, encoder_dir):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(6)
    tokenizer = AutoTokenizer.from_pretrained(encoder_dir, local_files_only=True)
    model = AutoModel.from_pretrained(encoder_dir, local_files_only=True).eval()
    output = np.empty((len(contexts), 2 * model.config.hidden_size), dtype=np.float16)
    order = sorted(range(len(contexts)), key=lambda i: sum(map(len, contexts[i])))
    with torch.inference_mode():
        for start in range(0, len(order), 96):
            indices = order[start:start + 96]
            focus, nearby = zip(*(contexts[i] for i in indices))
            tokens = tokenizer(list(focus), list(nearby), truncation="only_second",
                               max_length=128, padding=True, return_tensors="pt",
                               return_offsets_mapping=True)
            offsets = tokens.pop("offset_mapping")
            # Pool the first token of the marked amount and the full context.
            starts = torch.tensor([text.index("[ ") + 2 for text in focus])
            in_price = (offsets[:, :, 1] > starts[:, None]) & (tokens["token_type_ids"] == 0)
            if not in_price.any(dim=1).all():
                raise ValueError("Missing amount in tokenizer offsets")
            positions = in_price.int().argmax(dim=1)
            hidden = model(**tokens).last_hidden_state
            marker = hidden[torch.arange(len(indices)), positions]
            output[indices] = torch.cat((hidden[:, 0], marker), dim=1).numpy()
            if start % 9600 == 0:
                print(f"RuBERT-tiny2: {start + len(indices)}/{len(order)}", flush=True)
    return output


def context_vectors(rows, folder, encoder_dir):
    # The frozen model has no access to targets or corpus-level statistics.
    digest = hashlib.sha256()
    for path in (encoder_dir / "model.safetensors", encoder_dir / "tokenizer.json",
                 encoder_dir / "config.json", Path(solve.__file__), Path(hybrid.__file__)):
        digest.update(path.read_bytes())
    for row in rows:
        digest.update(row["payload"].encode())
    key = digest.hexdigest()
    path = folder / "contexts.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if archive["key"].item() == key:
                return archive["vectors"], archive["offsets"]
    contexts = []
    offsets = [0]
    for row in rows:
        extra = hybrid.additional_spans(json.loads(row["payload"]))
        for fragment, feature in solve.candidates(row, extra, include_bert_context=True):
            focus, nearby = feature[-1]
            # Bound the first sequence even for long punctuation-heavy messages.
            prefix, suffix = focus.split(f" [ {fragment} ] ", 1)
            contexts.append((prefix[-42:].replace("[", "(") + f" [ {fragment} ] " + suffix[:42], nearby))
        offsets.append(len(contexts))
    vectors = encode_contexts(contexts, encoder_dir)
    temp = folder / "contexts.tmp.npz"
    np.savez(temp, vectors=vectors, offsets=offsets, key=key)
    temp.replace(path)
    return vectors, np.asarray(offsets)


def read_data(data):
    labeled = oof.read_rows(data)
    test = solve.read_dialogs(data / "test.csv")
    return labeled, test

def gather_vectors(contexts, indices):
    vectors, offsets = contexts
    return np.concatenate([vectors[offsets[i]:offsets[i+1]] for i in indices]).astype(np.float32)


def fit_extra(train, held, contexts, train_indices, held_indices):
    from lightgbm import LGBMClassifier
    from scipy.sparse import hstack
    from sklearn.preprocessing import OneHotEncoder
    from xgboost import XGBClassifier

    probabilities = []
    boundary = solve.CATEGORICAL_FEATURE_COUNT
    for seed, depth, iterations in ((17, 5, 460), (83, 7, 400)):
        print(f"CatBoost depth {depth}, seed {seed}", flush=True)
        model = CatBoostClassifier(iterations=iterations, learning_rate=.09, depth=depth,
                                   cat_features=list(range(boundary)), verbose=False, random_seed=seed,
                                   thread_count=5, l2_leaf_reg=6, allow_writing_files=False)
        model.fit(train.features, train.labels)
        probabilities.append(model.predict_proba(held.features)[:, 1])

    encoder = OneHotEncoder(min_frequency=12, handle_unknown="ignore", dtype=np.float32)
    train_cat = encoder.fit_transform([row[:boundary] for row in train.features])
    held_cat = encoder.transform([row[:boundary] for row in held.features])
    x = hstack([train.numeric, train_cat], format="csr", dtype=np.float32)
    z = hstack([held.numeric, held_cat], format="csr", dtype=np.float32)
    trees = [
        LGBMClassifier(n_estimators=350, num_leaves=21, learning_rate=.06, reg_lambda=5.,
                       colsample_bytree=.85, random_state=23, n_jobs=4, verbosity=-1),
        XGBClassifier(n_estimators=400, max_depth=5, learning_rate=.075, reg_lambda=4.,
                      tree_method="hist", subsample=.9, colsample_bytree=.8, random_state=53, n_jobs=4),
    ]
    for tree in trees:
        print(type(tree).__name__, flush=True)
        tree.fit(x, train.labels)
        probabilities.append(tree.predict_proba(z)[:, 1])

    def design(dataset, indices):
        vectors = gather_vectors(contexts, indices)
        if len(vectors) != len(dataset.labels):
            raise ValueError("Mismatched RuBERT and regex candidate counts")
        return np.column_stack((vectors, dataset.numeric))

    print("RuBERT-tiny2 linear classifier", flush=True)
    classifier = make_pipeline(StandardScaler(), LogisticRegression(alpha=25., max_iter=500))
    classifier.fit(design(train, train_indices), train.labels)
    probabilities.append(classifier.predict_proba(design(held, held_indices))[:, 1])
    return np.column_stack(probabilities)


def model_scores(train_rows, held_rows, contexts, train_indices, held_indices, name, folder, cache):
    existing = presence.candidate_scores(train_rows, held_rows, cache / f"{name}.npz")
    original, base, specialist = existing
    held = hybrid.Examples(held_rows)
    path = folder / f"{name}.npz"
    key = presence.fingerprint(train_rows, held_rows)
    extra = None
    if path.exists() and path.stat().st_mtime_ns >= (folder / "contexts.npz").stat().st_mtime_ns:
        with np.load(path, allow_pickle=False) as archive:
            if archive["key"].item() == key:
                extra = archive["scores"]
    if extra is None:
        train = hybrid.Examples(train_rows)
        extra = fit_extra(train, held, contexts, train_indices, held_indices)
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, scores=extra, key=key)
        temp.replace(path)
    # First three columns are the stacked CatBoost and two raw-feature CatBoost models.
    scores = np.column_stack((original, extra, base))
    if scores.shape != (len(held.labels), 9) or not np.isfinite(scores).all():
        raise ValueError("Invalid candidate probabilities")
    return held, scores, specialist


def training_indices(rows, test):
    calibration = np.array([i for i, row in enumerate(rows) if row["source"] == "val"])
    # Match the order and de-duplication used to fit the saved deployment models.
    excluded = {rows[i]["payload"] for i in calibration} | {r["payload"] for r in test}
    labels = {}
    for row in rows:
        if row["source"] == "train":
            labels.setdefault(row["payload"], set()).add(row["target"])
    unique = {row["payload"]: i for i, row in enumerate(rows)
              if row["source"] == "train" and row["payload"] not in excluded
              and len(labels[row["payload"]]) == 1}
    return np.array(list(unique.values())), calibration, np.arange(len(rows), len(rows) + len(test))


def splits(rows, test, requested):
    if any(f != 0 for f in requested):
        for fold, train, calibration, valid in oof.partitions(rows, oof.group_ids(rows)):
            if fold in requested:
                yield fold, train, calibration, valid
    if 0 in requested:
        yield 0, *training_indices(rows, test)


def prepare(args, requested):
    rows, test = read_data(args.data)
    all_rows = rows + test
    contexts = context_vectors(all_rows, args.work_dir, args.encoder)
    for fold, train, calibration, valid in splits(rows, test, requested):
        name = f"scores-{fold}" if fold else "test-scores"
        print(f"Preparing {name}", flush=True)
        combined = np.concatenate((calibration, valid))
        held_rows = [all_rows[i] for i in combined]
        held, scores, specialist = model_scores([rows[i] for i in train], held_rows, contexts,
                                                train, combined, name, args.work_dir, args.cache)
        yield fold, calibration, valid, held, scores, specialist

METHODS = ("cascade", "catboost", "blend", "stack")


def meta_features(data, scores):
    # Compare each candidate with the strongest distinct price in this chat.
    logits = logit(np.clip(scores, .0001, .9999))
    features = []
    for group in data.groups():
        for i in group:
            competitors = [j for j in group if data.fragments[j] != data.fragments[i] and not data.blocked[j]]
            rival = scores[competitors, :7].max(axis=0) if competitors else np.zeros(7)
            votes = scores[i, :7]
            features.append([
                *logits[i], votes.mean(), votes.std(), rival.mean(), rival.max(),
                np.mean(votes > rival), np.log1p(len(competitors)),
                *(data.rows[data.chat_id[i]]["vertical"] == v for v in solve.VERTICALS),
            ])
    return np.asarray(features)


def stack_model():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=20., max_iter=500))


def stack_probabilities(data, scores, split):
    features = meta_features(data, scores)
    labels = data.labels
    strata = [f"{r['vertical']}-{r['target'] != solve.NONE}" for r in data.rows[:split]]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probabilities = np.full(len(labels), np.nan)
    # All occurrences of a price and all candidates of a chat stay together.
    def fit_predict(train, valid):
        model = stack_model()
        model.fit(features[train], labels[train])
        probabilities[valid] = model.predict_proba(features[valid])[:, 1]

    for train, valid in folds.split(strata, strata):
        fit_predict(np.isin(data.chat_id, train), np.isin(data.chat_id, valid))
    fit_predict(data.chat_id < split, data.chat_id >= split)
    if not np.isfinite(probabilities).all():
        raise ValueError("Incomplete stack predictions")
    return probabilities


def rank_and_repair(data, probabilities, split, local):
    calibration, valid = data.rows[:split], data.rows[split:]
    top = hybrid.top_candidates(data, probabilities)
    ranked, thresholds = hybrid.predict(calibration, valid, data, top, "reranker_rules")
    common = top[split:]
    local_top = services.replace_services(valid, common, local)
    return services.service_branch(valid, ranked, common, local_top), thresholds


def predict(data, scores, specialist, split, methods):
    # Columns: old CatBoost stack, two CatBoost seeds, LightGBM, XGBoost,
    # RuBERT-tiny2, local TF-IDF, numeric HistGradientBoosting, dialogue TF-IDF.
    probabilities = {
        "cascade": scores[:, 0],
        "catboost": scores[:, :3].mean(axis=1),
        "blend": scores[:, :7] @ [.35, .10, .10, .10, .10, .15, .10],
    }
    if "stack" in methods:
        probabilities["stack"] = stack_probabilities(data, scores, split)
    service_rows = services.services(data.rows)
    service_top = hybrid.top_candidates(hybrid.Examples(service_rows), specialist)
    local = service_top[len(services.services(data.rows[:split])):]
    answers, thresholds = {}, {}
    for key in methods:
        answers[key], thresholds[key] = rank_and_repair(data, probabilities[key], split, local)
    return answers, thresholds


def check_answers(row, answers):
    messages = json.loads(row["payload"])
    buyers = [m.get("text") or "" for m in messages if not m["side"]]
    for key, price in answers.items():
        if not price or (price != solve.NONE and not any(price in body for body in buyers)):
            raise ValueError(f"{row['chat_id']}: invalid price from {key}")


def evaluate(args):
    labeled = oof.read_rows(args.data)
    results = [None] * len(labeled)
    folds = []
    for fold, cal, valid, held, scores, specialist in prepare(args, range(1, oof.FOLDS + 1)):
        answers, thresholds = predict(held, scores, specialist, len(cal), METHODS)
        for pos, index in enumerate(valid):
            row = labeled[index]
            if results[index] is not None:
                raise ValueError("Duplicate OOF row")
            items = {name: answers[name][pos][1] for name in METHODS}
            check_answers(row, items)
            results[index] = dict(source=row["source"], source_row=row["source_row"], fold=fold,
                                  chat_id=row["chat_id"], vertical=row["vertical"], target=row["target"],
                                  **items)
        part = [results[i] for i in valid]
        metrics = {name: oof.metrics(part, name) for name in METHODS}
        folds.append({"fold": fold, "thresholds": thresholds, "scores": metrics})
        print(f"Fold {fold}", {key: round(m["macro_f1"], 5) for key, m in metrics.items()}, flush=True)
    if any(row is None for row in results):
        raise ValueError("Incomplete OOF coverage")
    unique = oof.clean_indices(labeled, oof.group_ids(labeled), range(len(labeled)))
    clean = [results[i] for i in unique]
    summary = {
        "rows": len(results), "scores": {name: oof.metrics(results, name) for name in METHODS},
        "unique_consistent": {name: oof.metrics(clean, name) for name in METHODS},
        "paired_unique": {name: presence.compare(clean, name) for name in METHODS[1:]},
        "folds": folds,
    }
    for key, metrics in summary["scores"].items():
        solve.report(key, metrics["verticals"])
    with (args.work_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (args.work_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return max(METHODS, key=lambda key: summary["scores"][key]["macro_f1"])


def export(args, method):
    _, cal, _, held, scores, specialist = next(prepare(args, [0]))
    answers, _ = predict(held, scores, specialist, len(cal), [method])
    test = held.rows[len(cal):]
    for row, (_, price) in zip(test, answers[method], strict=True):
        check_answers(row, {method: price})
    solve.write_predictions(test, answers[method], hybrid.DECISION, args.output)


def full_stack_inputs(args, data, selected):
    """Align the outer holdout of each fold to the deduplicated labeled chats."""
    positions = {index: pos for pos, index in enumerate(selected)}
    seen = set()
    size = data.offsets[len(selected)]
    probabilities = np.full(size, np.nan)
    features = None
    for fold, cal, valid, held, scores, _ in prepare(args, range(1, oof.FOLDS + 1)):
        matrix = meta_features(held, scores)
        if features is None:
            features = np.full((size, matrix.shape[1]), np.nan)
        boundary = held.offsets[len(cal)]
        # The fold-specific stacker sees only the inner calibration set.
        model = stack_model().fit(matrix[:boundary], held.labels[:boundary])
        outer = model.predict_proba(matrix[boundary:])[:, 1]
        for j, index in enumerate(valid, start=len(cal)):
            if index not in positions:
                continue
            dest = positions[index]
            start, end = held.offsets[j:j + 2]
            a, b = data.offsets[dest:dest + 2]
            if (index in seen or data.rows[dest] != held.rows[j]
                    or data.fragments[a:b] != held.fragments[start:end]):
                raise ValueError(f"Misaligned OOF candidates in fold {fold}, row {index}")
            seen.add(index)
            features[a:b] = matrix[start:end]
            probabilities[a:b] = outer[start - boundary:end - boundary]
    if (len(seen) != len(selected) or features is None
            or not np.isfinite(features).all() or not np.isfinite(probabilities).all()):
        raise ValueError("Missing out-of-fold predictions for full training")
    return features, probabilities


def export_full(args):
    rows, test = read_data(args.data)
    groups = oof.group_ids(rows + test)
    selected = oof.clean_indices(rows, groups, range(len(rows)))
    test_indices = np.arange(len(rows), len(rows) + len(test))
    selected = selected[~np.isin(groups[selected], groups[test_indices])]
    train = [rows[i] for i in selected]
    print(f"Full training: {len(train)} unique dialogs from {len(rows)} rows", flush=True)
    contexts = context_vectors(rows + test, args.work_dir, args.encoder)
    held, scores, specialist = model_scores(train, test, contexts, selected, test_indices,
                                             "full-test", args.work_dir, args.cache)
    data = hybrid.Examples(train + test)
    features, oof_probs = full_stack_inputs(args, data, selected)
    model = stack_model().fit(features, data.labels[:len(oof_probs)])
    test_probs = model.predict_proba(meta_features(held, scores))[:, 1]
    local = hybrid.top_candidates(hybrid.Examples(services.services(test)), specialist)
    predictions, thresholds = rank_and_repair(
        data, np.concatenate((oof_probs, test_probs)), len(train), local,
    )
    for row, (_, price) in zip(test, predictions, strict=True):
        check_answers(row, {"stack": price})
    solve.write_predictions(test, predictions, hybrid.DECISION, args.output)
    report = {
        "input_rows": len(rows), "training_rows": len(train),
        "training_by_source": {s: sum(r["source"] == s for r in train) for s in ("train", "val")},
        "services_training_rows": len(services.services(train)),
        "oof_candidates": len(oof_probs), "thresholds": thresholds,
        "test_rows": len(test), "output": str(args.output),
    }
    (args.work_dir / "full-training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов"))
    parser.add_argument("--work-dir", type=Path, default=Path(".tools/ensemble"))
    parser.add_argument("--cache", type=Path, default=Path(".tools/presence"))
    parser.add_argument("--encoder", type=Path, default=Path(".tools/rubert-tiny2"))
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", type=int, nargs="+", choices=range(oof.FOLDS + 1),
                      help="Cache model scores, 1-5 for OOF, 0 for test")
    mode.add_argument("--submit", choices=METHODS[1:], help="Predict test with a specified ensemble")
    mode.add_argument("--evaluate-only", action="store_true")
    mode.add_argument("--full", action="store_true",
                      help="Refit the stacked ensemble on train and val using outer OOF calibration")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("answer_ensemble_full.csv" if args.full else "answer_ensemble.csv")
    args.work_dir.mkdir(exist_ok=True, parents=True)
    args.cache.mkdir(exist_ok=True, parents=True)
    csv.field_size_limit(2**30)
    if args.prepare:
        for fold, *_ in prepare(args, args.prepare):
            print(f"Prepared split {fold}", flush=True)
        return
    if not args.evaluate_only and args.output.exists():
        parser.error("Choose a new --output path to preserve existing submissions")
    if args.full:
        export_full(args)
        return
    if args.submit:
        export(args, args.submit)
        return
    best = evaluate(args)
    print(f"Best OOF result: {best}", flush=True)
    if best != "cascade" and not args.evaluate_only:
        export(args, best)


if __name__ == "__main__":
    main()





