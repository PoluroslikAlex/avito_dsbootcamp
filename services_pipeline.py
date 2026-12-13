"""Evaluate and export an independent Services branch for dialogue_hybrid.py."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

import dialogue_hybrid as hybrid
import reranker_experiment as ranker
import solve


SERVICE = "Services"
REVERSE_SCALE = re.compile(r"(?<!\w)(?:тысяч|тыщ|тыс\.?|миллионов|млн\.?)\s+(\d{1,3}(?:[.,]\d+)?)(?!\d)", re.I)
BUDGET = re.compile(r"бюджет|рассчитыв|уложи|ориентируюсь|потолок|максимум|пределах|не дороже|выделил")
BOOKING = re.compile(r"запис|заброни|забер|закаж|заказ|нанять|давайте|готов[аы]?|выполн|сдела[еий]|сможете|соглас|устроит|возьм[её]те")
PAYMENT = re.compile(r"платить|оплат|запла[чт]|предлага|дам\b|догов|сторгу|мой вариант|по рукам|наш[её]л дешевле")
TARIFF = re.compile(r"тариф|стои[тм]|цен[ауые]|прайс|правильно|получается|обойд[её]тся|выйдет|у вас|пишете|указан")
SCHEDULE = re.compile(r"свободн|часов|врем[яе]|занято|вечер[аоу]|утра|дата|числ[ао]|перенес|во сколько")
RATE = re.compile(r"^\s*(?:/|за\s+|в\s+|на\s+)(?:\d+\s*)?(?:ч\b|час|смен|сут|мин|месяц|день|метр|кв|чел|точк|шт|км|вс[её]|заказ|работ)")
QUANTITY = re.compile(r"^\s*(?:человек|чел\b|детей|реб[её]н|гост|пассаж|дн|час|мину|кг|км|м[²2]|кв|месяц|руб/|мин\b|числ|штук|мест|шт\b|соток|машин|тонн|раза|лет|год|метр|этаж|см\b|мм\b)")
MONEY = re.compile(r"руб|₽|тыс|тыщ|млн|миллион|\d\s*(?:[тркk]|тр)\b")
PRICE_QUESTION = re.compile(r"(?:какой|какую|ваш|на какой|сколько|какая).{0,35}(?:бюджет|цен|сумм|готов|рассчитыва|предлож)|на что рассчитыва")
DEAL_REPLY = re.compile(r"сдела[ею]|смогу|не получится|мало|миним|дешев|маловато|готов|за такую|соглас|хорошо|договорил|устроит|скидк|за эти|за столько|дороже|ниже")


def services(rows):
    return [row for row in rows if row["vertical"] == SERVICE]


def service_data(rows):
    data = hybrid.Examples(rows)
    for row, group in zip(rows, data.groups(), strict=True):
        messages = json.loads(row["payload"])
        bodies = [(m["text"] or "").lower() for m in messages]
        seller_indices = [i for i, m in enumerate(messages) if m["side"]]
        for j in group:
            feature = data.features[j]
            pos = feature[solve.CATEGORICAL_FEATURE_COUNT + 4]
            start = feature[solve.CATEGORICAL_FEATURE_COUNT + 9]
            fragment = data.fragments[j].lower()
            body = bodies[pos]
            left, right = body[:start], body[start + len(fragment):]
            before = " ".join(bodies[i] for i in seller_indices if i < pos)[-250:]
            reply = " ".join(bodies[i] for i in seller_indices if i > pos)[:250]
            context = left[-48:] + " @ " + right[:48]
            value = data.values[j]
            feature.extend([
                bool(RATE.match(right)), bool(QUANTITY.match(right)), bool(MONEY.search(fragment)),
                bool(re.search(r"\b(?:к|до|после|в|с)\s*$", left)) and 0 <= value <= 31,
                bool(re.search(r"\b(?:за|до|по|хотя бы|на)\s*$", left)),
                bool(re.search(r"\b(?:есть|сделать|готов|бюджет|уложиться|рассчитывал[аи]?)\s*(?:до|в|за|на)?\s*$", left)),
                bool(re.match(r"\s*(?:устроит|готов|подойд[её]т|сделаете|сможете|можно|реально)", right)),
                bool(re.search(r"[:/]\s*$", left) or re.match(r"\s*[:/]\d", right)),
                bool(re.search(r"<[^>]*$", left) and re.match(r"[^<]*>", right)),
                bool(PRICE_QUESTION.search(before)), bool(DEAL_REPLY.search(reply)),
                bool(re.fullmatch(r"[\s.,!?]*(?:за|до|давайте|можно)?\s*", left) and len(right.strip()) < 3),
                len(re.findall(r"\d+", body)), value <= 24, 25 <= value <= 60,
            ])
            for pattern in (BUDGET, BOOKING, PAYMENT, TARIFF, SCHEDULE, MONEY):
                feature.extend(bool(pattern.search(part)) for part in (context, body, before, reply))
            data.context[j] += " " + hybrid.tagged(left[-28:], "near_left") + " " + hybrid.tagged(right[:28], "near_right")
    data.numeric = np.array([f[solve.CATEGORICAL_FEATURE_COUNT:] for f in data.features], dtype=float)
    return data


def service_repair(row, price):
    price = hybrid.refine(row, price)
    # Approximate sums such as "тысяч 10" have the scale before the number.
    reverse = set()
    for message in json.loads(row["payload"]):
        if message["side"]:
            continue
        text = message["text"] or ""
        for match in REVERSE_SCALE.finditer(text):
            if price == match[1] or (price == solve.NONE and BUDGET.search(text.lower())):
                reverse.add(match[0])
    return next(iter(reverse)) if len(reverse) == 1 else price


def service_training(train, held):
    excluded = {r["payload"] for r in held}
    targets = {}
    for row in train:
        targets.setdefault(row["payload"], set()).add(row["target"])
    unique = {r["payload"]: r for r in services(train)
              if r["payload"] not in excluded and len(targets[r["payload"]]) == 1}
    return service_data(list(unique.values()))

def service_options(held, general_scores, specialist, specialist_scores):
    indices = [i for i, chat in enumerate(held.chat_id) if held.rows[chat]["vertical"] == SERVICE]
    if [held.fragments[i] for i in indices] != specialist.fragments:
        raise ValueError("General and Services candidates are not aligned")
    general = general_scores[indices]
    return {
        "services": hybrid.top_candidates(specialist, specialist_scores),
        "combined": hybrid.top_candidates(specialist, .50 * specialist_scores + .50 * general),
    }


def replace_services(rows, original, replacements):
    positions = iter(replacements)
    if len(replacements) != len(services(rows)):
        raise ValueError("Unexpected number of Services predictions")
    return [next(positions) if row["vertical"] == SERVICE else item
            for row, item in zip(rows, original, strict=True)]


def branch_predictions(rows, top, baseline, splits):
    best = [items[0] if items else (0., solve.NONE) for items in top]
    output = list(baseline)
    for fit, valid in splits:
        _, thresholds = solve.tune([rows[i] for i in fit], [best[i] for i in fit])
        for i in valid:
            row = rows[i]
            if row["vertical"] == SERVICE:
                price = best[i][1] if ranker.accepted(row, top[i], thresholds) else solve.NONE
                answer = service_repair(row, price)
                output[i] = (float(answer != solve.NONE), answer)
    return output


def report(rows, name, predictions):
    scores = hybrid.metrics(rows, name, predictions)
    counts = Counter()
    for row, (_, price) in zip(rows, predictions, strict=True):
        if row["vertical"] != SERVICE:
            continue
        target = row["target"]
        if price == target:
            counts["correct" if price != solve.NONE else "correct_none"] += 1
        elif price == solve.NONE:
            counts["missed"] += 1
        elif target == solve.NONE:
            counts["false_price"] += 1
        else:
            counts["wrong_fragment"] += 1
    print(dict(counts), flush=True)
    scores["services"] = dict(counts)
    return scores

# Services include quotes per unit and bookings as well as requests to buy goods.
# Amounts describing a completed sale are not a new offer.
PAST_DEAL = re.compile(r"(?:продан[аоы]?|продал[аи]?|уехал[аои]?|ушл[аои]|купил[аи]?|приобр[её]л[аи]?)\s+(?:уже\s+)?за\s*$")
OTHER_SOURCE = re.compile(r"^\s+(?:уже\s+)?(?:купил[аи]?|заказал[аи]?)\b")
SPENT = re.compile(r"\b(?:потратили|израсходован\w*|закончился|исчерпан\w*|как и не было|потрачен\w*)\b")
WISH = re.compile(r"\b(?:хотел[аи]? (?:бы|заказать)|хочу|можно ли|получится ли|возможность|сможете|можете|ищу|нужно)\b")
APPROX = re.compile(r"(?:за|до|в пределах|на сумму)\s*(?:[±~]|[+-]\s*[+-]|примерно|около)?\s*$")
ESTIMATE = re.compile(r"(?:рассчитыва[лую]\w*|думал[аи]?|хотелось бы|планировал[аи]?)\s+(?:на\s+)?(?:в райо?не|порядка|где-то|примерно|около|до)\s*$")
CONFIRM = re.compile(r"\b(?:устроит|интересно|записаться|забронировать|договоримся|подойд[её]т|согласны|по рукам)\b")


def service_decision(row, original):
    price = service_repair(row, original)
    excluded = []
    offers = set()
    for message in json.loads(row["payload"]):
        if message["side"]:
            continue
        text = message["text"] or ""
        for match in solve.AMOUNT.finditer(text):
            if not match["number"]:
                continue
            left = text[:match.start()].lower()
            right = text[match.end():].lower()
            candidate = match[0].rstrip(".")
            # A past advertising spend describes the previous campaign.
            spent = re.search(r"\bбюджет\w*\s*[:=—-]?\s*$", left) and SPENT.search(right[:100])
            past = bool(PAST_DEAL.search(left) or OTHER_SOURCE.search(right) or spent)
            if candidate == price or match[0] == price:
                excluded.append(past)
            if price != solve.NONE or past:
                continue
            if (QUANTITY.match(right) or hybrid.MEASURE.search(right) or hybrid.excluded(SERVICE, left, right)
                    or re.search(r"\bмл$", candidate.lower()) or re.match(r"\s*-\s*х\b", right)
                    or hybrid.RISK.search(left[-45:] + right[:35]) or re.match(r"\s*[-–—]\s*\d", right)):
                continue
            if re.search(r"не\s+(?:готов[аы]?|могу|хочу|буду|смогу)\b", left[-55:]):
                continue
            explicit = ESTIMATE.search(left) or re.search(r"готов[аы]? (?:заплатить|оплатить|отдать)\s*$", left)
            request = (APPROX.search(left) and WISH.search(left[-100:]) and hybrid.amount(candidate) >= 100
                       and not re.search(r"\b(?:лучше|дорого|раньше)\b", right[:40]))
            rate = RATE.match(right) and CONFIRM.search(right[:100])
            per_unit = (MONEY.search(candidate) and re.search(r"\b(?:один|одна|каждый|каждая|за)\s+\w+\s*$", left)
                        and CONFIRM.search(right[:140]))
            if explicit or request or rate or per_unit:
                offers.add(candidate)
    if excluded and all(excluded):
        return solve.NONE
    if price == solve.NONE and len(offers) == 1:
        return next(iter(offers))
    return price


def service_branch(rows, predictions, general, specialist, *, rules=True, agreement=True):
    result = []
    for row, (_, price), common, local in zip(rows, predictions, general, specialist, strict=True):
        if row["vertical"] == SERVICE:
            # Allow the specialist to recover a missing price only on agreement.
            if agreement and price == solve.NONE and common and local:
                common_score, candidate = common[0]
                local_score, local_price = local[0]
                if candidate == local_price and (common_score + local_score) / 2 >= .40:
                    price = candidate
            if rules:
                price = service_decision(row, price)
        result.append((float(price != solve.NONE), price))
    return result

def validate(val, held, top, alternatives):
    splits = list(ranker.validation_splits(val))
    groups = ranker.build_groups(val, top, hybrid.subset(held, 0, len(val)))
    _, ranked = ranker.validate(val, top, groups, splits=splits, verbose=False)
    baseline = hybrid.repair(val, ranked)
    results = {"baseline": report(val, "baseline", baseline)}
    for name, candidates in alternatives.items():
        predictions = branch_predictions(val, candidates, baseline, splits)
        results[name] = report(val, name, predictions)
    local = alternatives["services"]
    for name, rules, agreement in (("agreement_only", False, True), ("rules_only", True, False),
                                   ("cascade", True, True)):
        predictions = service_branch(val, baseline, top, local, rules=rules, agreement=agreement)
        results[name] = report(val, name, predictions)
    return results


def read_submission(test, path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["chat_id", "target_price"]:
            raise ValueError(f"Incorrect header in {path}")
        submitted = list(reader)
    by_id = {r["chat_id"]: r["target_price"] for r in submitted}
    if (len(submitted) != len(test) or by_id.keys() != {r["chat_id"] for r in test}
            or not all(by_id.values())):
        raise ValueError(f"Missing, duplicate or empty predictions in {path}")
    return [(float(by_id[r["chat_id"]] != solve.NONE), by_id[r["chat_id"]]) for r in test]


def export(args, val, test, held, general_scores, specialist, local_scores):
    top = hybrid.top_candidates(held, general_scores)
    alternatives = service_options(held, general_scores, specialist, local_scores)
    branches = {key: replace_services(held.rows, top, values) for key, values in alternatives.items()}
    split = len(val)
    results = validate(val, held, top[:split], {k: v[:split] for k, v in branches.items()})

    base = read_submission(test, args.base)
    general = top[split:]
    local = branches["services"][split:]
    predictions = service_branch(test, base, general, local)
    changes = Counter()
    for row, (_, old), (_, new) in zip(test, base, predictions, strict=True):
        if new == old:
            continue
        if row["vertical"] != SERVICE:
            raise ValueError("Unexpected change outside Services")
        if new != solve.NONE and not any(
            new in (message["text"] or "") for message in json.loads(row["payload"]) if not message["side"]
        ):
            raise ValueError(f"Fragment not found in buyer text for {row['chat_id']}")
        if old == solve.NONE:
            changes["added"] += 1
        elif new == solve.NONE:
            changes["removed"] += 1
        else:
            changes["replaced"] += 1
    details = {
        "val_rows": len(val), "services_val": len(services(val)),
        "services_test": len(services(test)), "scores": results, "test_changes": dict(changes),
        "validation_note": "Service heuristics were developed after inspecting val errors.",
    }
    args.metrics.parent.mkdir(exist_ok=True, parents=True)
    args.metrics.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print("Test changes", dict(changes), flush=True)
    solve.write_predictions(test, predictions, hybrid.DECISION, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов"))
    parser.add_argument("--base", type=Path, default=Path("answer_dialogue_hybrid.csv"))
    parser.add_argument("--output", type=Path, default=Path("answer_services.csv"))
    parser.add_argument("--metrics", type=Path, default=Path(".tools/hybrid-cpu/services-metrics.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new --output path to preserve existing submissions")
    csv.field_size_limit(2**30)
    train = solve.read_dialogs(args.data / "train.csv")
    val = solve.read_dialogs(args.data / "val.csv")
    test = solve.read_dialogs(args.data / "test.csv")
    read_submission(test, args.base)
    held = hybrid.Examples(val + test)
    general_scores = hybrid.fit_stack(hybrid.training_data(args.data, val, test), held)
    specialist = service_data(services(val + test))
    service_train = service_training(train, val + test)
    print(f"Services training: {len(service_train.rows)} dialogs", flush=True)
    local_scores = hybrid.fit_stack(service_train, specialist)
    export(args, val, test, held, general_scores, specialist, local_scores)


if __name__ == "__main__":
    main()






