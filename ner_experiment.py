import argparse
import csv
import hashlib
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
from gliner2 import AutoExtractor
from gliner2.training.trainer import ExtractorTrainer, TrainingConfig
from huggingface_hub import snapshot_download

import solve


MODEL = "fastino/gliner2.5-multi-v1"
REVISION = "cf5593a5d45e3bbf204b9df621b13b1c0cf25ee3"
LABELS = {
    "buyer_acceptable_price": (
        "Exact amount this buyer offers or is willing to pay for goods or services. "
        "Include the currency or magnitude suffix when present. "
        "Exclude units of measurement, discounts, delivery, past prices and prices "
        "mentioned only in a question. For a budget range extract its upper end."
    )
}
LABEL = next(iter(LABELS))
EDGE = re.compile(r"^(?:(?:за|до|максимум)\s+)+", re.IGNORECASE)


def windows(row):
    messages = json.loads(row["payload"])
    texts = [message.get("text") or "" for message in messages]
    for index, message in enumerate(messages):
        buyer = texts[index]
        if message["side"] or not buyer.strip():
            continue
        previous = ""
        if index:
            role = "Продавец" if messages[index - 1]["side"] else "Покупатель"
            previous = f"{role}: {texts[index - 1][-160:]}\n"
        prefix = previous + "Покупатель: "
        for start in range(0, len(buyer), 500):
            part = buyer[start:start + 620]
            yield index, start, prefix, part
            if start + len(part) == len(buyer):
                break


def few_shot_examples(rows, count, seed):
    groups = defaultdict(list)
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    for row in shuffled:
        target = row["target"]
        positive = target != solve.NONE
        key = row["vertical"], positive
        if len(groups[key]) >= count:
            continue
        for _, _, prefix, body in windows(row):
            starts = {start for start, _, _ in solve.spans(body)}
            if positive:
                # The CSV has one answer per chat. Keep only unambiguous weak labels.
                if body.count(target) != 1 or target in prefix:
                    continue
                start = body.index(target)
                end = start + len(target)
                if any(not start <= candidate < end for candidate in starts):
                    continue
                if (start and body[start - 1].isalnum()) or (end < len(body) and body[end].isalnum()):
                    continue
                spans = [{"text": target, "start": len(prefix) + start,
                          "end": len(prefix) + end}]
            else:
                if not starts:
                    continue
                spans = []
            groups[key].append({
                "input": prefix + body,
                "output": {"entities": {LABEL: spans}, "entity_descriptions": LABELS},
            })
            break
    print("Few-shot examples", {str(key): len(group) for key, group in groups.items()}, flush=True)
    return [example for group in groups.values() for example in group]


def load_model(device, checkpoint=None):
    if checkpoint is None:
        checkpoint = snapshot_download(
            MODEL, revision=REVISION,
            allow_patterns=["config.json", "encoder_config/*", "tokenizer*", "model.safetensors",
                            "special_tokens_map.json", "added_tokens.json", "spm.model"],
        )
    return AutoExtractor.from_pretrained(str(checkpoint), map_location=device)


def extract(model, rows, batch_size):
    found = defaultdict(lambda: defaultdict(set))
    origins = defaultdict(list)
    for row in rows:
        for index, shift, prefix, body in windows(row):
            origins[prefix + body].append((row["chat_id"], index, shift, len(prefix)))
    texts = sorted(origins, key=len)
    print(f"NER inference: {len(texts)} unique windows across {len(rows)} chats", flush=True)

    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset:offset + batch_size]
            results = model.batch_extract_entities(
                batch, LABELS, batch_size=batch_size, include_spans=True, threshold=0.1,
            )
            for text, result in zip(batch, results, strict=True):
                for entity in result["entities"].get(LABEL, []):
                    start, end = entity["start"], entity["end"]
                    if not 0 <= start < end <= len(text):
                        continue
                    fragment = text[start:end]
                    stripped = fragment.lstrip()
                    cleaned_start = start + len(fragment) - len(stripped)
                    edge = EDGE.match(stripped)
                    if edge:
                        cleaned_start += edge.end()
                    cleaned_end = cleaned_start + len(text[cleaned_start:end].rstrip(" ?!\t\r\n"))
                    if cleaned_end > cleaned_start:
                        for chat, index, shift, prefix_length in origins[text]:
                            if start >= prefix_length:
                                found[chat][index].add((
                                    shift + cleaned_start - prefix_length,
                                    shift + cleaned_end - prefix_length,
                                ))
            if offset and offset // batch_size % 50 == 0:
                print(f"NER inference: {offset}/{len(texts)} windows", flush=True)
    return found


def sample(rows, per_vertical, seed, sample_services=False):
    if not per_vertical:
        return rows
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row["vertical"]].append(row)
    selected = []
    for vertical, group in groups.items():
        subset = rng.sample(group, min(per_vertical, len(group)))
        selected.extend(group if vertical == "Services" and not sample_services else subset)
    return selected


def zero_shot_spans(model, rows, args):
    fingerprint = hashlib.sha256()
    fingerprint.update(str(args.checkpoint or REVISION).encode())
    fingerprint.update(json.dumps(LABELS).encode())
    for row in rows:
        fingerprint.update(json.dumps([row["chat_id"], row["payload"]]).encode())
    cache = args.work_dir / f"zero-{fingerprint.hexdigest()[:16]}.json"
    if args.reuse_zero and cache.exists():
        with cache.open(encoding="utf-8") as file:
            data = json.load(file)
        return {chat: {int(index): [tuple(span) for span in offsets]
                       for index, offsets in messages.items()}
                for chat, messages in data.items()}

    extracted = extract(model, rows, args.batch_size)
    with cache.open("w", encoding="utf-8") as file:
        json.dump({chat: {index: sorted(offsets) for index, offsets in messages.items()}
                   for chat, messages in extracted.items()}, file)
    return extracted


def compare(name, model, rows, data, thresholds):
    _, _, fragments, offsets = data
    covered = defaultdict(int)
    positive = defaultdict(int)
    for index, row in enumerate(rows):
        if row["target"] != solve.NONE:
            positive[row["vertical"]] += 1
            covered[row["vertical"]] += row["target"] in fragments[offsets[index]:offsets[index + 1]]
    verticals = {row["vertical"] for row in rows}
    print(name, "coverage", {v: f"{covered[v]}/{positive[v]}"
                             for v in solve.VERTICALS if v in verticals}, flush=True)
    ranked = solve.best_candidates(model, data)
    scores = solve.evaluate(rows, ranked, thresholds)
    if verticals == {"Services"}:
        predicted, correct = 0, 0
        for row, (score, fragment) in zip(rows, ranked):
            if fragment != solve.NONE and score >= thresholds["Services"]:
                predicted += 1
                correct += fragment == row["target"]
        print(f"{name} Services={scores['Services']:.4f} "
              f"(exact={correct}, predicted={predicted}, reference={positive['Services']})",
              flush=True)
    else:
        solve.report(name, scores)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов"))
    parser.add_argument("--work-dir", type=Path, default=Path(".tools/ner-experiment"))
    parser.add_argument("--eval-per-vertical", type=int, default=80,
                        help="Sample this many rows per vertical except Services, which is always "
                             "evaluated in full. Set to 0 to use all of val.csv.")
    parser.add_argument("--services-only", action="store_true", help="Evaluate only Services")
    parser.add_argument("--sample-services", action="store_true",
                        help="Apply --eval-per-vertical to Services as well")
    parser.add_argument("--shots", type=int, default=12, help="Positive and negative examples per vertical")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--checkpoint", type=Path, help="Local copy of the base checkpoint")
    parser.add_argument("--adapter", type=Path, help="Evaluate a saved few-shot adapter")
    parser.add_argument("--export-spans", type=Path,
                        help="Save candidate offsets for the selected validation chats and exit")
    parser.add_argument("--classifier", type=Path, help="Reuse a CatBoost model trained on regex candidates")
    parser.add_argument("--reuse-zero", action="store_true", help="Reuse cached zero-shot spans")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    csv.field_size_limit(2**30)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"Device: {device}", flush=True)
    train, val = [solve.read_dialogs(args.data / f"{split}.csv") for split in ("train", "val")]
    validation = ([row for row in val if row["vertical"] == "Services"] if args.services_only
                  else sample(val, args.eval_per_vertical, 42, args.sample_services))
    print(f"Validation chats: {len(validation)}", flush=True)
    model = load_model(device, args.checkpoint)
    if args.export_spans:
        if args.adapter:
            model.load_adapter(str(args.adapter))
        extracted = extract(model, validation, args.batch_size)
        with args.export_spans.open("w", encoding="utf-8") as file:
            json.dump({row["chat_id"]: {
                index: sorted(offsets)
                for index, offsets in extracted.get(row["chat_id"], {}).items()
            } for row in validation}, file)
        return
    print("Zero-shot extraction", flush=True)
    zero = zero_shot_spans(model, validation, args)

    if args.classifier:
        classifier = solve.CatBoostClassifier().load_model(str(args.classifier))
    else:
        classifier = solve.train_classifier(solve.build(train))
    thresholds = {"Goods": .44, "Transport": .32, "Realty": .34, "Services": .19}
    compare("Regex + CatBoost", classifier, validation, solve.build(validation), thresholds)
    compare("Zero-shot NER + CatBoost", classifier, validation,
            solve.build(validation, zero, include_regex=False), thresholds)
    compare("Zero-shot NER + regex + CatBoost", classifier, validation,
            solve.build(validation, zero), thresholds)

    if args.adapter:
        model.load_adapter(str(args.adapter))
    elif args.shots:
        examples = few_shot_examples(train, args.shots, 42)
        dataset = args.work_dir / "train.jsonl"
        with dataset.open("w", encoding="utf-8") as file:
            for example in examples:
                file.write(json.dumps(example, ensure_ascii=False) + "\n")
        config = TrainingConfig(
            output_dir=str(args.work_dir / "lora"), num_epochs=args.epochs,
            batch_size=2, task_lr=5e-4, use_lora=True, lora_r=8, lora_alpha=16,
            lora_target_modules=["encoder.query", "encoder.value"],
            save_adapter_only=True, fp16=device == "cuda", num_workers=0,
            logging_steps=10,
        )
        trainer = ExtractorTrainer(model, config)
        trainer.train(train_data=str(dataset))
        model = trainer.model

    if args.adapter or args.shots:
        print("Few-shot extraction", flush=True)
        few = extract(model, validation, args.batch_size)
        compare("Few-shot NER + CatBoost", classifier, validation,
                solve.build(validation, few, include_regex=False), thresholds)
        compare("Few-shot NER + regex + CatBoost", classifier, validation,
                solve.build(validation, few), thresholds)


if __name__ == "__main__":
    main()
