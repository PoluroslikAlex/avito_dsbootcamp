"""Train the CPU price ensemble. Optionally compare with exported RuBERT top-3 files."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

import reranker_experiment as ranker
import solve


# Context cues distinguish offers and budget limits from quotes and questions.
OFFER = re.compile(r"забер|возьм|беру\b|куплю|отда(?:шь|дите)|продад|сдадите|предлож|готов|давайте|устроит|можно за|оплачу|дам\b|рассмотр")
LIMIT = re.compile(r"бюджет|предел|потолок|рассчитыв|уложи|на руках|максим|дороже не|не более|располага")
QUOTED = re.compile(r"други[ех]|наш[её]л|предлагают|предложили|брал[аи]? за|покупал|в объявлен|у вас|уже платил|видел")
ASK = re.compile(r"сколько|поч[её]м|стои[тм]|какая цена|расценк|прайс|правильно|получается|выходит|верно")
RESPONSE = re.compile(r"мал[оа]|готов|соглас|устро|отда[мю]|договор|дешев|миним|низк|уступ|торг|извин|нет\b|забирай|хорошо|не получится|край")
MEASURE = re.compile(r"^\s*(?:км|мм|см|кг|кв|м[²2]|лс|шт\w*|час\w*|минут\w*|дн\w*|лет|год\w*|метр\w*|чел\w*|соток|этаж\w*|месяц\w*)\b|^\s*[%×:]")
FEE = re.compile(r"(?:\bскидк[аиу]|\bскинете|сбросите|доплат[ауые]|доплачу)\s*(?:на\s*)?[:=\-]?\s*$")
SHIPPING = re.compile(r"(?:доставк[ау]|пересылк[ау]|за ремонт)\s*(?:стоит|выйдет)?\s*[:=\-]?\s*$")
REJECTION = re.compile(r"^\s*(?:я\s+|мне\s+|мы\s+)?(?:не потян|не осил|не готов|слишком дорого|за пределами бюджета)")
COMPOUND = re.compile(r"(?<!\d)\d{1,3}\s*(?:млн\.?|миллион(?:а|ов)?|лям(?:а|ов)?)\s*\d{1,3}(?!\d)(?:\s*(?:тыс(?:яч[аи]?)?\.?|т\.?)(?!\w))?(?:\s*руб(?:лей|ля)?\b)?", re.I)
WORD_PRICE = re.compile(r"(?<!\w)(?:четыреста|шестьсот|семьсот|восемьсот|девятьсот|семьдесят|восемьдесят|девяносто|полтинник|полторашк[ау]|тыщу|тыща|сотню)(?:\s+(?:тысяч[аи]?|рублей|тыщ))?(?!\w)", re.I)
EXTRA_UNIT = re.compile(r"(?<!\d)\d+(?:[,.]\d+)?\s*(?:тыр|т[ыи]ш|тсч|тч|тыч|т\.?\s*р\.?|дирхам(?:а|ов)?)(?!\w)", re.I)
RANGE = re.compile(r"\d\s*(?:тыс\.?|млн|[кт])?\s*[-–—]\s*$")
DECISION = dict.fromkeys(solve.VERTICALS, .5)


def additional_spans(messages):
    extra = {}
    for i, message in enumerate(messages):
        if not message["side"]:
            extra[i] = {m.span() for pattern in (COMPOUND, WORD_PRICE, EXTRA_UNIT)
                        for m in pattern.finditer(message["text"] or "")}
    return extra


def mask(text):
    return re.sub(r"\d+(?:[.,]\d+)?", "0", text.lower())


def tagged(text, role):
    return " ".join(role + "_" + word for word in solve.TOKEN.findall(mask(text)))


def excluded(vertical, left, right):
    if FEE.search(left) or REJECTION.search(right) or re.match(r"^\s+(?:доплаты|скидки|скидка)\b", right):
        return True
    if vertical != "Services" and (SHIPPING.search(left) or re.match(r"^\s+за доставку\b", right)):
        return True
    return False


def amount(fragment):
    compound = COMPOUND.fullmatch(fragment)
    if compound:
        millions, thousands = re.findall(r"\d+", fragment)
        return int(millions) * 1_000_000 + int(thousands) * 1000
    return solve.magnitude(fragment)[0]


def comparisons(value, amounts):
    return [len(amounts), value in amounts, any(value < x <= value * 1.7 for x in amounts),
            any(value * .55 <= x < value for x in amounts)]


class Examples:
    def __init__(self, rows):
        self.rows = rows
        self.chat_text = []
        self.local = []
        self.context = []
        self.features = []
        self.fragments = []
        self.values = []
        self.blocked = []
        self.offsets = [0]
        self.chat_id = []
        self.labels = []
        for i, row in enumerate(rows):
            self.add_dialog(i, row)
            self.offsets.append(len(self.labels))
        self.chat_id = np.asarray(self.chat_id, dtype=int)
        self.labels = np.asarray(self.labels, dtype=int)
        self.chat_labels = np.array([r.get("target", solve.NONE) != solve.NONE for r in rows], dtype=int)
        self.numeric = np.array([row[solve.CATEGORICAL_FEATURE_COUNT:] for row in self.features], dtype=float)

    def add_dialog(self, index, row):
        messages = json.loads(row["payload"])
        extra = additional_spans(messages)
        texts = [(message["text"] or "").lower() for message in messages]
        vertical = row["vertical"]
        self.chat_text.append(vertical + " " + " ".join(
            tagged(t, "seller" if m["side"] else "buyer") for t, m in zip(texts, messages)
        ))
        sellers = [i for i, message in enumerate(messages) if message["side"]]
        quotes = {i: [amount(m[0]) for m in solve.AMOUNT.finditer(texts[i]) if m["number"]] for i in sellers}
        for fragment, features in solve.candidates(row, extra):
            # solve.candidates stores the message index and original character offset.
            numbers = features[solve.CATEGORICAL_FEATURE_COUNT:]
            pos, start = numbers[4], numbers[9]
            body = texts[pos]
            left, right = body[:start], body[start + len(fragment):]
            previous = [i for i in sellers if i < pos]
            following = [i for i in sellers if i > pos]
            before = " ".join(texts[i] for i in previous[-2:])[-240:]
            after = " ".join(texts[i] for i in following[:2])[:240]
            nearby = left[-65:] + " @ " + right[:65]
            value = amount(fragment)
            blocked = excluded(vertical, left, right)
            features.extend(int(vertical == v) for v in solve.VERTICALS)
            features.extend([
                len(texts), len(sellers), pos / max(len(texts) - 1, 1),
                len(previous), len(following), value % 100 == 0, value % 1000 == 0,
                1900 <= value <= 2035, bool(re.search(r"[а-яё₽$]", fragment.lower())),
                fragment.endswith("."), bool(re.search(r"\s", fragment)), blocked,
                bool(MEASURE.search(right)), bool(RANGE.search(left)),
                bool(re.match(r"^\s*[-–—]\s*\d", right)), bool(re.search(r"\bза\s*$", left)),
                bool(re.search(r"\bдо\s*$", left)), bool(re.search(r"(?:от|с)\s*$", left)),
                bool(re.match(r"^\s*(?:за|в)\s+(?:сутки|час|день|месяц|смену)\b", right)),
                bool(re.fullmatch(r"[\s!?,.]*", right)), bool(re.search(r"\d", before)),
                bool(re.search(r"\d", after)), bool(COMPOUND.fullmatch(fragment)),
            ])
            for context in (nearby, before, after):
                features.extend(int(bool(p.search(context))) for p in (OFFER, LIMIT, QUOTED, ASK, RESPONSE))
            for positions in (previous, following):
                features.extend(comparisons(value, [x for i in positions for x in quotes[i]]))
            self.local.append(mask(left[-70:]) + " @ " + mask(right[:70]))
            self.context.append(" ".join([vertical, tagged(left[-120:], "left"), tagged(right[:120], "right"),
                                          tagged(before, "before"), tagged(after, "after")]))
            self.features.append(features)
            self.fragments.append(fragment)
            self.values.append(value)
            self.blocked.append(blocked)
            self.chat_id.append(index)
            self.labels.append(int(fragment == row.get("target")))

    def groups(self):
        for start, end in zip(self.offsets[:-1], self.offsets[1:], strict=True):
            yield range(start, end)


def word_matrix(train, held):
    vectorizer = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=3,
                                 max_features=100_000, sublinear_tf=True)
    return vectorizer.fit_transform(train), vectorizer.transform(held)


def text_scores(train, held, y, local=None):
    x, z = word_matrix(train, held)
    if local is not None:
        chars = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=4,
                                max_features=130_000, sublinear_tf=True)
        x = hstack([x, chars.fit_transform(local[0])], format="csr")
        z = hstack([z, chars.transform(local[1])], format="csr")
    model = LogisticRegression(solver="lbfgs", alpha=.2, max_iter=220, tol=1e-5)
    return model.fit(x, y).predict_proba(z)[:, 1]


def base_scores(train, fit, held, predict):
    a = np.flatnonzero(np.isin(train.chat_id, fit))
    b = np.flatnonzero(np.isin(held.chat_id, predict))
    chat_scores = text_scores([train.chat_text[i] for i in fit],
                              [held.chat_text[i] for i in predict], train.chat_labels[fit])
    local_scores = text_scores([train.context[i] for i in a], [held.context[i] for i in b],
                               train.labels[a], ([train.local[i] for i in a], [held.local[i] for i in b]))
    numeric_model = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=19,
                                                    l2_regularization=3, early_stopping=False, random_state=42)
    numeric_model.fit(train.numeric[a], train.labels[a])
    structured = numeric_model.predict_proba(held.numeric[b])[:, 1]
    by_chat = np.zeros(len(held.rows))
    by_chat[predict] = chat_scores
    return b, np.column_stack((local_scores, structured, by_chat[held.chat_id[b]]))


def stack_features(data, scores):
    matrix = []
    for group in data.groups():
        for i in group:
            same = [j for j in group if data.fragments[j] == data.fragments[i]]
            others = [j for j in group if data.fragments[j] != data.fragments[i]]
            higher = [j for j in others if data.values[j] > data.values[i]]
            lower = [j for j in others if data.values[j] < data.values[i]]
            rival = scores[others, :2].max(axis=0) if others else np.zeros(2)
            comparative = [*scores[i], *rival, *(scores[i, :2] - rival), len(same),
                           *scores[same, :2].max(axis=0), len(others), len(higher), len(lower)]
            for peers in (higher, lower):
                comparative.extend(scores[peers, :2].max(axis=0) if peers else [0., 0.])
            matrix.append([*data.features[i], *comparative])
    return matrix


def fit_stack(train, held, *, return_base=False):
    split = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    strata = [f"{r['vertical']}-{flag}" for r, flag in zip(train.rows, train.chat_labels)]
    groups = [r["payload"] for r in train.rows]
    scores = np.full((len(train.features), 3), np.nan)
    for i, (fit, valid) in enumerate(split.split(train.rows, strata, groups), 1):
        print(f"Training base classifiers, fold {i}/5", flush=True)
        indices, scores_fold = base_scores(train, fit, train, valid)
        scores[indices] = scores_fold
    if not np.isfinite(scores).all():
        raise ValueError("Missing out-of-fold predictions")
    print("Refitting on train and scoring held-out dialogs", flush=True)
    _, predictions = base_scores(train, np.arange(len(train.rows)), held, np.arange(len(held.rows)))
    print("Training CatBoost on out-of-fold features", flush=True)
    classifier = CatBoostClassifier(iterations=650, depth=6, learning_rate=.075, l2_leaf_reg=6,
                                    random_seed=42, thread_count=6, verbose=False, allow_writing_files=False)
    classifier.fit(stack_features(train, scores), train.labels,
                   cat_features=list(range(solve.CATEGORICAL_FEATURE_COUNT)))
    probabilities = classifier.predict_proba(stack_features(held, predictions))[:, 1]
    if return_base:
        return probabilities, predictions
    return probabilities


def training_data(data, val, test):
    held_payloads = {row["payload"] for row in val + test}
    raw = solve.read_dialogs(data / "train.csv")
    targets = {}
    for row in raw:
        targets.setdefault(row["payload"], set()).add(row["target"])
    unique = {r["payload"]: r for r in raw if len(targets[r["payload"]]) == 1
              and r["payload"] not in held_payloads}
    print(f"Using {len(unique)} unique training chats from {len(raw)}", flush=True)
    return Examples(list(unique.values()))

# Recover explicit offers and correct price boundaries in the original message.
DIRECT_LEFT = re.compile(
    r"\b(?:мой бюджет|бюджет|рассчитываю на|предлагаю|могу предложить|готов[аы]? заплатить|"
    r"могу дать|давайте за|заберу за|куплю за|возьму за|максимум на руках|могу уложиться в)"
    r"\s*(?:до|около)?\s*[:=—-]?\s*$"
)
DIRECT_RIGHT = re.compile(
    r"^[\s,!?-]*(?:я )?(?:заберу|куплю|беру|возьму|готов[аы]? забрать|могу предложить|и по рукам)\b"
)
RISK = re.compile(r"доплат|залог|доставк|скидк|обмен|ремонт|вложени|рассроч|кредит|пробег|не могу|не готов|не заберу|потратил")
RATE = re.compile(r"^\s*(?:за|в)\s+(?:сутки|час|день|смену|месяц)\s*\?")
INTERVAL = re.compile(
    rf"(?<!\d)({solve.NUMBER})\s*(?:тыс\.?|млн|[кт])?\s*[-–—]\s*"
    rf"({solve.NUMBER}(?:{solve.SPACE}*{solve.UNIT}(?!\w))?(?:{solve.SPACE}*{solve.CURRENCY}(?!\w))?)", re.I
)


def top_candidates(data, probabilities, bert_top=None):
    result = []
    for chat, group in enumerate(data.groups()):
        neural = {} if bert_top is None else {fragment: score for score, fragment in bert_top[chat]}
        by_fragment = {}
        for i in group:
            if data.blocked[i]:
                continue
            fragment = data.fragments[i]
            score = float(probabilities[i])
            if bert_top is not None:
                extra = any(pattern.fullmatch(fragment) for pattern in (COMPOUND, WORD_PRICE, EXTRA_UNIT))
                if not extra or fragment in neural:
                    score = .60 * score + .40 * neural.get(fragment, 0)
            by_fragment[fragment] = max(score, by_fragment.get(fragment, 0))
        result.append(sorted(((p, f) for f, p in by_fragment.items()), reverse=True)[:3])
    return result


def refine(row, original):
    offers = set()
    for message in json.loads(row["payload"]):
        if message["side"]:
            continue
        text = message["text"] or ""
        if original != solve.NONE:
            if original not in text:
                continue
            for match in COMPOUND.finditer(text):
                if match[0].startswith(original) or match[0].endswith(original):
                    return match[0].rstrip(".")
            for match in INTERVAL.finditer(text):
                if match[1] == original and amount(match[1]) < amount(match[2]):
                    return match[2].rstrip(".")
            continue
        if RISK.search(text.lower()):
            continue
        for match in solve.AMOUNT.finditer(text):
            if not match["number"]:
                continue
            left, right = text[:match.start()].lower(), text[match.end():].lower()
            if MEASURE.search(right) or excluded(row["vertical"], left, right):
                continue
            explicit = DIRECT_LEFT.search(left) or DIRECT_RIGHT.search(right)
            rate = row["vertical"] == "Services" and not left.strip() and RATE.search(right)
            if (explicit or rate) and not re.match(r"\s*[-–—]\s*\d", right):
                offers.add(match[0].rstrip("."))
    return next(iter(offers)) if len(offers) == 1 else original


def repair(rows, predictions):
    result = []
    for row, (_, price) in zip(rows, predictions, strict=True):
        answer = refine(row, price)
        result.append((float(answer != solve.NONE), answer))
    return result


def metrics(rows, name, predictions):
    scores = solve.evaluate(rows, predictions, DECISION)
    solve.report(name, scores)
    errors = Counter()
    for row, (_, predicted) in zip(rows, predictions, strict=True):
        if row["target"] != predicted:
            if predicted == solve.NONE:
                errors["missed"] += 1
            elif row["target"] == solve.NONE:
                errors["false_price"] += 1
            else:
                errors["wrong_fragment"] += 1
    return {"macro_f1": sum(scores.values()) / 4, "verticals": scores, "errors": dict(errors)}


def paired_interval(rows, baseline, hybrid):
    rng = np.random.default_rng(42)
    deltas = []
    for vertical in solve.VERTICALS:
        indicators = []
        for row, (_, first), (_, second) in zip(rows, baseline, hybrid, strict=True):
            if row["vertical"] != vertical:
                continue
            gold = row["target"]
            indicators.append((gold != solve.NONE, first != solve.NONE, second != solve.NONE,
                               first == gold != solve.NONE, second == gold != solve.NONE))
        patterns, counts = np.unique(indicators, axis=0, return_counts=True)
        sampled = rng.multinomial(len(indicators), counts / counts.sum(), size=10000)
        gold, old, new, correct_old, correct_new = (sampled @ patterns).T
        deltas.append(2 * correct_new / (gold + new) - 2 * correct_old / (gold + old))
    return np.quantile(np.mean(deltas, axis=0), [.025, .975]).tolist()


def subset(data, first, last):
    start, end = data.offsets[first], data.offsets[last]
    return (data.features[start:end], data.labels[start:end], data.fragments[start:end],
            [offset - start for offset in data.offsets[first:last + 1]])


def evaluate(val, data, shortlists):
    predictions = {}
    for family, top in shortlists.items():
        val_top = top[:len(val)]
        dataset = None if family == "rubert" else subset(data, 0, len(val))
        groups = ranker.build_groups(val, val_top, dataset)
        direct, ranked = ranker.validate(val, val_top, groups, verbose=False)
        predictions[family + "/top1"] = direct
        predictions[family + "/reranker"] = ranked
        if family != "rubert":
            predictions[family + "/top1_rules"] = repair(val, direct)
            predictions[family + "/reranker_rules"] = repair(val, ranked)
    results = {name: metrics(val, name, choices) for name, choices in predictions.items()}
    hybrid = max((key for key in results if not key.startswith("rubert/")),
                 key=lambda key: results[key]["macro_f1"])
    interval = None
    if "rubert/reranker" in predictions:
        interval = paired_interval(val, predictions["rubert/reranker"], predictions[hybrid])
    return results, hybrid, interval


def predict(val, test, data, top, method):
    val_top, test_top = top[:len(val)], top[len(val):]
    raw = [items[0] if items else (0., solve.NONE) for items in val_top]
    _, thresholds = solve.tune(val, raw)
    predictions = [(1., items[0][1]) if ranker.accepted(row, items, thresholds) else (0., solve.NONE)
                   for row, items in zip(test, test_top, strict=True)]
    if method.startswith("reranker"):
        groups = ranker.build_groups(val, val_top, subset(data, 0, len(val)))
        accepted = [i for i, row in enumerate(val) if ranker.accepted(row, val_top[i], thresholds)]
        model, _ = ranker.fit(groups, accepted)
        test_groups = ranker.build_groups(test, test_top, subset(data, len(val), len(data.rows)))
        multi = [i for i, (_, price) in enumerate(predictions) if price != solve.NONE and len(test_top[i]) > 1]
        for i, position in zip(multi, ranker.predict_positions(model, test_groups, multi), strict=True):
            predictions[i] = (1., test_top[i][position][1])
    if method.endswith("_rules"):
        predictions = repair(test, predictions)
    return predictions, thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов"))
    parser.add_argument("--bert-dir", type=Path,
                        help="Also compare RuBERT and a 60/40 blend using val-top3.json and test-top3.json")
    parser.add_argument("--metrics", type=Path, default=Path(".tools/hybrid-cpu/dialogue-metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("answer_dialogue_hybrid.csv"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new --output path to preserve existing submissions")
    csv.field_size_limit(2**30)
    val = solve.read_dialogs(args.data / "val.csv")
    test = solve.read_dialogs(args.data / "test.csv")
    bert_top = None
    if args.bert_dir is not None:
        bert_top = (ranker.read_top(args.bert_dir / "val-top3.json", val)
                    + ranker.read_top(args.bert_dir / "test-top3.json", test))
    held = Examples(val + test)
    train = training_data(args.data, val, test)
    scores = fit_stack(train, held)
    finish(args, val, test, held, scores, bert_top)


def finish(args, val, test, held, scores, bert_top):
    coverage = Counter()
    for row, group in zip(val, held.groups()):
        if row["target"] != solve.NONE and any(held.labels[i] for i in group):
            coverage[row["vertical"]] += 1
    print(f"Coverage on val: {sum(coverage.values())} {dict(coverage)}", flush=True)
    shortlists = {"stack": top_candidates(held, scores)}
    if bert_top is not None:
        shortlists["rubert"] = bert_top
        shortlists["blend"] = top_candidates(held, scores, bert_top)
    results, selected, interval = evaluate(val, held, shortlists)
    family, method = selected.split("/")
    predictions, thresholds = predict(val, test, held, shortlists[family], method)
    for row, (_, fragment) in zip(test, predictions, strict=True):
        messages = json.loads(row["payload"])
        if fragment != solve.NONE and not any(
                fragment in (m["text"] or "") for m in messages if not m["side"]):
            raise ValueError(f"Prediction absent from buyer messages: {row['chat_id']}")
    report = {"val_rows": len(val), "exact_candidates": coverage, "scores": results,
              "selected_hybrid": selected, "paired_delta_95": interval, "test_thresholds": thresholds}
    args.metrics.parent.mkdir(exist_ok=True, parents=True)
    args.metrics.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {selected}", flush=True)
    if interval is not None:
        print(f"Paired 95% interval versus RuBERT reranker: {interval}", flush=True)
    solve.write_predictions(test, predictions, DECISION, args.output)


if __name__ == "__main__":
    main()


