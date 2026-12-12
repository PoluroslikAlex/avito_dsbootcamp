import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import solve


class ContextClassifier:
    def __init__(self):
        self.words = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=80_000,
            token_pattern=r"(?u)\b\w+\b|[?!%₽]", sublinear_tf=True,
        )
        self.characters = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=3,
            max_features=60_000, sublinear_tf=True,
        )
        self.categories = OneHotEncoder(handle_unknown="ignore")
        self.numbers = StandardScaler()
        self.classifier = LogisticRegression(C=2, solver="liblinear", max_iter=500, random_state=42)

    def design(self, features, fit=False):
        context = [row[-1] for row in features]
        boundary = solve.CATEGORICAL_FEATURE_COUNT
        categorical = [row[:boundary] for row in features]
        numerical = np.asarray([row[boundary:-1] for row in features], dtype=np.float64)
        parts = [
            encoder.fit_transform(values) if fit else encoder.transform(values)
            for encoder, values in ((self.words, context), (self.characters, context),
                                    (self.categories, categorical), (self.numbers, numerical))
        ]
        return hstack([*parts[:3], csr_matrix(parts[3])], format="csr")

    def fit(self, data):
        features, labels, _, _ = data
        self.classifier.fit(self.design(features, fit=True), labels)
        return self

    def predict_proba(self, features):
        return self.classifier.predict_proba(self.design(features))


def cross_calibrated(rows, ranked):
    strata = [f"{row['vertical']}-{row['target'] != solve.NONE}" for row in rows]
    split = StratifiedKFold(5, shuffle=True, random_state=42)
    heldout = [(0.0, solve.NONE)] * len(rows)
    for calibration, validation in split.split(rows, strata):
        _, thresholds = solve.tune([rows[i] for i in calibration],
                                   [ranked[i] for i in calibration])
        for i in validation:
            score, fragment = ranked[i]
            accepted = score >= thresholds[rows[i]["vertical"]]
            heldout[i] = (1.0, fragment) if accepted else (0.0, solve.NONE)
    return solve.evaluate(rows, heldout, dict.fromkeys(solve.VERTICALS, .5))


def compare(name, rows, ranked):
    _, thresholds = solve.tune(rows, ranked)
    tuned = solve.evaluate(rows, ranked, thresholds)
    heldout = cross_calibrated(rows, ranked)
    for label, scores in (("tuned on val", tuned), ("cross-calibrated", heldout)):
        solve.report(f"{name}, {label}", scores)


def report_coverage(name, rows, dataset):
    features, labels, _, offsets = dataset
    covered = dict.fromkeys(solve.VERTICALS, 0)
    positive = dict.fromkeys(solve.VERTICALS, 0)
    for index, row in enumerate(rows):
        if row["target"] != solve.NONE:
            vertical = row["vertical"]
            positive[vertical] += 1
            covered[vertical] += any(labels[offsets[index]:offsets[index + 1]])
    print(name, f"candidates={len(features)}", "coverage",
          {v: f"{covered[v]}/{positive[v]}" for v in solve.VERTICALS}, flush=True)


def load_spans(path):
    with path.open(encoding="utf-8") as file:
        spans = json.load(file)
    return {chat: {int(index): [tuple(span) for span in offsets]
                   for index, offsets in messages.items()}
            for chat, messages in spans.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов"))
    parser.add_argument("--catboost", type=Path, help="Reuse a CatBoost model trained on regex candidates")
    parser.add_argument("--ner-spans", type=Path,
                        help="Saved GLiNER offsets for all validation chats")
    args = parser.parse_args()
    csv.field_size_limit(2**30)
    train, val = [solve.read_dialogs(args.data / f"{split}.csv") for split in ("train", "val")]
    print("Training logistic regression on regex candidates", flush=True)
    text_model = ContextClassifier().fit(solve.build(train, include_context=True))
    tree_model = (solve.CatBoostClassifier().load_model(str(args.catboost)) if args.catboost
                  else solve.train_classifier(solve.build(train)))
    regex_data = solve.build(val)
    report_coverage("Regex", val, regex_data)
    compare("Regex + CatBoost", val, solve.best_candidates(tree_model, regex_data))
    compare("Regex + logistic regression", val,
            solve.best_candidates(text_model, solve.build(val, include_context=True)))

    if args.ner_spans:
        extracted = load_spans(args.ner_spans)
        if extracted.keys() != {row["chat_id"] for row in val}:
            raise ValueError("GLiNER offsets must cover every validation chat ID")
        for name, regex in (("GLiNER", False), ("Regex + GLiNER", True)):
            tree_data = solve.build(val, extracted, include_regex=regex)
            text_data = solve.build(val, extracted, include_regex=regex, include_context=True)
            report_coverage(name, val, tree_data)
            compare(f"{name} + CatBoost", val, solve.best_candidates(tree_model, tree_data))
            compare(f"{name} + logistic regression", val,
                    solve.best_candidates(text_model, text_data))


if __name__ == "__main__":
    main()
