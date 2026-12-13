import argparse
import csv
import json
import math
import re
from bisect import bisect_left
from pathlib import Path

from catboost import CatBoostClassifier


VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"
CATEGORICAL_FEATURE_COUNT = 12
SPACE = r"[ \u00a0\u202f]"
RUBLE = r"(?:руб(?:лей|ля|ль)?\.?|рэ|р\.?|₽)"
THOUSAND = rf"(?:тысяч(?:а|и|у)?|тысч|тыщ(?:а|и|у)?|тыс\.?|т\.?(?:{SPACE}*{RUBLE})?|[kк])"
MILLION = r"(?:млн\.?|мл\.?|мил(?:лион(?:а|ов)?)?\.?|м\.?|лям(?:а|ов)?)"
CURRENCY = rf"(?:{RUBLE}|дирхам(?:ов)?|€|\$)"
UNIT = rf"(?:{THOUSAND}|{MILLION}|{CURRENCY})"
NUMBER = r"\d+(?:[ \u00a0\u202f.]\d{3}(?!\d))*(?:[,.]\d+)?"
WORD_NUMBER = (
    r"(?:полтора|полторы|одна|один|две|два|три|четыре|пять|шесть|семь|восемь|"
    r"девять|десять|(?:один|две|три|четыр|пят|шест|сем|восем|девят)надцать|"
    r"двадцать|тридцать|сорок|пятьдесят|шестьдесят|сто|двести|триста|пятьсот|"
    r"штук[ау]|тысяч[ау]|миллион|мильон|лям|сотк[ау]|полтинник|двестиписят)"
)
AMOUNT = re.compile(
    rf"(?<!\d)(?P<number>{NUMBER})(?!\d)"
    rf"(?P<suffix>{SPACE}*(?:{UNIT})(?![а-яёa-z]))?"
    rf"(?P<currency>{SPACE}*{CURRENCY}(?![а-яёa-z]))?"
    rf"|(?<!\w)(?P<words>{WORD_NUMBER}(?:{SPACE}+{WORD_NUMBER}){{0,3}}"
    rf"(?:{SPACE}+(?:{UNIT}|сот(?:ня|ни|ен)|штук[аи]?))?"
    rf"(?:{SPACE}+{CURRENCY})?)(?!\w)",
    re.IGNORECASE,
)
TOKEN = re.compile(r"[а-яёa-z]+|\d+|[^\s]", re.IGNORECASE)
SIGNALS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"забер|возьм|куплю|готов|приед|предлага|заплачу|беру",
        r"бюджет|максимум|потолок|рассчитыва|устроит|на руках|могу",
        r"торг|уступ|скид|подвин|сниз|сброс|последн|миним",
        r"обмен|доплат|плюсом",
        r"достав|пересыл|такси|почт",
        r"цен[ауы]|стоим|стоит|дорого|дешев|объявлен",
        r"год|пробег|размер|памят|дюйм|метр|артикул|модель",
        r"здравствуйте|добрый|привет|доброе",
        r"соглас|по рукам|договор|подойдет|подойдёт",
    )
]


def read_dialogs(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def spans(text):
    for match in AMOUNT.finditer(text):
        start = match.start()
        ends = {match.end()}
        if match["number"]:
            ends.add(match.end("number"))
            if match["suffix"] and match["currency"]:
                ends.add(match.end("suffix"))
        for end in sorted(ends):
            fragment = text[start:end]
            yield start, end, fragment
            if fragment.endswith("."):
                yield start, end - 1, fragment[:-1]


def magnitude(fragment):
    number = re.match(NUMBER, fragment)
    if not number:
        return 0.0, "словами"
    digits = re.sub(SPACE, "", number[0])
    digits = re.sub(r"\.(?=\d{3}(?:\D|$))", "", digits)
    suffix = fragment[number.end():].strip().lower()
    if re.fullmatch(rf"{MILLION}(?:{SPACE}*{CURRENCY})?", suffix):
        multiplier, unit = 1_000_000, "млн"
    elif re.fullmatch(rf"{THOUSAND}(?:{SPACE}*{CURRENCY})?", suffix):
        multiplier, unit = 1000, "тыс"
    else:
        multiplier, unit = 1, suffix or "без единицы"
    return float(digits.replace(",", ".")) * multiplier, unit


def edge_tokens(text, width, reverse=False):
    words = TOKEN.findall(text.lower())
    if reverse:
        words.reverse()
    tokens = [re.sub(r"\d+", "#", token) for token in words[:width]]
    return tokens + [""] * (width - len(tokens))


def candidates(row, extracted=None, include_regex=True, include_context=False,
               include_bert_context=False, buyer_only=False, bert_history=1):
    messages = json.loads(row["payload"])
    texts = [message.get("text") or "" for message in messages]
    matches = []
    for index, (message, body) in enumerate(zip(messages, texts)):
        offsets = []
        if not message["side"]:
            if include_regex:
                offsets.extend((start, end) for start, end, _ in spans(body))
            if extracted is not None:
                offsets.extend(sorted(set(extracted.get(index, ())).difference(offsets)))
        matches.append([(start, end, body[start:end]) for start, end in offsets])
    if buyer_only:
        indices = [index for index, message in enumerate(messages) if not message["side"]]
        messages = [messages[index] for index in indices]
        texts = [texts[index] for index in indices]
        matches = [matches[index] for index in indices]
    values = sorted({magnitude(fragment)[0] for group in matches for _, _, fragment in group})
    for index, (body, group) in enumerate(zip(texts, matches)):
        if not group:
            continue
        previous = texts[index - 1] if index else ""
        following = texts[index + 1] if index + 1 < len(texts) else ""
        if include_bert_context:
            previous_role = "Продавец" if index and messages[index - 1]["side"] else "Покупатель"
            following_role = ("Продавец" if index + 1 < len(texts) and messages[index + 1]["side"]
                              else "Покупатель")
            nearby = "\n".join(
                f"{role}: {message}" for role, message in (
                    (previous_role, previous[-150:]), (following_role, following[:110])
                ) if message
            )
            for distance in range(2, min(index, bert_history) + 1):
                position = index - distance
                earlier = texts[position]
                if earlier:
                    role = "Продавец" if messages[position]["side"] else "Покупатель"
                    line = f"Ранее ({distance} реплики назад), {role}: {earlier[-120:]}"
                    nearby = "\n".join(part for part in (nearby, line) if part)
        for start, end, fragment in group:
            before, after = body[:start], body[end:]
            value, unit = magnitude(fragment)
            categories = (
                [row["vertical"], unit]
                + edge_tokens(before[-120:], 4, reverse=True)
                + edge_tokens(after[:120], 4)
                + edge_tokens(previous[-120:], 2, reverse=True)
            )
            numerical = [
                math.log1p(value), bisect_left(values, value), len(values),
                int(value == values[-1]), index, len(texts) - index - 1,
                len(body), len(fragment), len(group), start, len(after),
                int(not before.strip()), int(not after.strip()),
                int("?" in body), int(any(c in fragment for c in ",.")),
                int(bool(re.search(r"[-–—]\s*$", before))),
                int(bool(re.match(r"\s*[-–—]\s*\d", after))),
                int(bool(re.match(rf"{SPACE}*{UNIT}(?!\w)", after, re.IGNORECASE))),
                int(bool(index and messages[index - 1]["side"])),
            ]
            signal_windows = (before[-55:], after[:55], previous[-200:], following[:200])
            numerical.extend(int(bool(pattern.search(window)))
                             for window in signal_windows for pattern in SIGNALS)
            features = categories + numerical
            if include_context:
                context = (
                    f"vertical_{row['vertical']} previous: {previous[-180:]} "
                    f"buyer: {before[-240:]} amount_start {fragment} amount_end {after[:240]} "
                    f"next: {following[:180]}"
                )
                features.append(re.sub(r"\d+", "0", context))
            if include_bert_context:
                focus = f"Покупатель: {before[-115:]} [ {fragment} ] {after[:115]}"
                features.append((focus, nearby))
            yield fragment, features


def build(rows, extracted=None, include_regex=True, include_context=False,
          include_bert_context=False, buyer_only=False, bert_history=1):
    features, labels, fragments, boundaries = [], [], [], [0]
    for row in rows:
        row_spans = extracted.get(row["chat_id"], {}) if extracted is not None else None
        for fragment, feature in candidates(row, row_spans, include_regex, include_context,
                                            include_bert_context, buyer_only, bert_history):
            features.append(feature)
            fragments.append(fragment)
            labels.append(int(fragment == row.get("target") and fragment != NONE))
        boundaries.append(len(features))
    return features, labels, fragments, boundaries


def train_classifier(dataset, iterations=900):
    features, labels, _, _ = dataset
    model = CatBoostClassifier(
        iterations=iterations, depth=6, learning_rate=0.1, random_seed=42,
        thread_count=6, verbose=False, allow_writing_files=False,
    )
    model.fit(features, labels, cat_features=list(range(CATEGORICAL_FEATURE_COUNT)))
    return model


def best_candidates(model, dataset):
    features, _, fragments, boundaries = dataset
    if not features:
        return [(0.0, NONE)] * (len(boundaries) - 1)
    scores = model.predict_proba(features)[:, 1]
    result = []
    for start, end in zip(boundaries, boundaries[1:]):
        if start == end:
            result.append((0.0, NONE))
        else:
            best = max(range(start, end), key=scores.__getitem__)
            result.append((float(scores[best]), fragments[best]))
    return result


def evaluate(rows, ranked, thresholds):
    counts = {vertical: [0, 0, 0] for vertical in VERTICALS}
    for row, (score, fragment) in zip(rows, ranked):
        vertical, target = row["vertical"], row["target"]
        predicted = fragment != NONE and score >= thresholds[vertical]
        counts[vertical][0] += predicted
        counts[vertical][1] += target != NONE
        counts[vertical][2] += predicted and fragment == target
    return {
        vertical: 2 * correct / (predicted + positive) if predicted + positive else 0
        for vertical, (predicted, positive, correct) in counts.items()
    }


def tune(rows, ranked):
    grid = [n / 100 for n in range(5, 96)]
    scores = {threshold: evaluate(rows, ranked, dict.fromkeys(VERTICALS, threshold))
              for threshold in grid}
    common = max(grid, key=lambda threshold: sum(scores[threshold].values()))
    separate = {
        vertical: max(grid, key=lambda threshold: (
            scores[threshold][vertical], -abs(threshold - common)
        ))
        for vertical in VERTICALS
    }
    return dict.fromkeys(VERTICALS, common), separate


def report(name, scores):
    print(name, " ".join(f"{key}={value:.4f}" for key, value in scores.items()),
          f"macro-F1={sum(scores.values()) / len(scores):.4f}", flush=True)


def write_predictions(rows, ranked, thresholds, path):
    ids = [row["chat_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate chat_id in test.csv")
    if len(ranked) != len(ids):
        raise ValueError("One prediction per test chat is required")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        for row, (score, fragment) in zip(rows, ranked, strict=True):
            target = fragment if score >= thresholds[row["vertical"]] else NONE
            writer.writerow([row["chat_id"], target])
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        output = list(reader)
        if (reader.fieldnames != ["chat_id", "target_price"]
                or [row["chat_id"] for row in output] != ids
                or any(not row["target_price"] for row in output)):
            raise ValueError(f"Invalid prediction file: {path}")
    print(f"Wrote {len(output)} predictions to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--iterations", type=int, default=900)
    args = parser.parse_args()
    csv.field_size_limit(2**30)
    train, val, test = [read_dialogs(args.data / f"{split}.csv")
                        for split in ("train", "val", "test")]
    training = build(train)
    validation = build(val)
    print(f"Candidates: train={len(training[0])}, val={len(validation[0])}", flush=True)
    for vertical in VERTICALS:
        indices = [i for i, row in enumerate(val)
                   if row["vertical"] == vertical and row["target"] != NONE]
        offsets = validation[3]
        covered = sum(val[i]["target"] in validation[2][offsets[i]:offsets[i + 1]]
                      for i in indices)
        print(f"Coverage {vertical}: {covered}/{len(indices)}", flush=True)
    model = train_classifier(training, args.iterations)
    val_ranked = best_candidates(model, validation)
    common, thresholds = tune(val, val_ranked)
    report("Common threshold", evaluate(val, val_ranked, common))
    report("Per-vertical thresholds", evaluate(val, val_ranked, thresholds))
    print("Thresholds", thresholds, flush=True)

    write_predictions(test, best_candidates(model, build(test)), thresholds, args.output)


if __name__ == "__main__":
    main()
