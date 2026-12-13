import argparse
import csv
import json
from pathlib import Path

import torch
from safetensors.torch import load_model, save_model
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import solve
from bert_experiment import (CandidateDataset, MODEL, REVISION, PriceBert, group_loss,
                             rank, save_top, training_batches)
from reranker_experiment import accepted, build_groups, fit, predict_positions


def finetune(model, checkpoint, data, indices, tokenizer, device, args, label, seed):
    load_model(model, str(checkpoint))
    torch.manual_seed(seed)
    model.train()
    batches = training_batches(data, args.batch_size, seed, allowed_groups=indices)
    if not batches:
        raise ValueError(f"{label}: no usable dialogue groups")
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": 1e-5},
        {"params": [*model.output.parameters(), model.none], "lr": 5e-5},
    ])
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, len(batches) // 10),
                                                 len(batches))
    running_loss = 0.0
    print(f"{label}: {sum(map(len, batches))} usable dialogues, "
          f"{len(batches)} optimization steps", flush=True)
    for step, groups in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        loss = group_loss(model, data, groups, tokenizer, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        running_loss += loss.item()
        if step % 25 == 0 or step == len(batches):
            print(f"{label} step {step}/{len(batches)}, "
                  f"mean loss={running_loss / step:.4f}", flush=True)


def out_of_fold_top(model, val, val_data, tokenizer, device, args):
    strata = [f"{row['vertical']}-{row['target'] != solve.NONE}" for row in val]
    split = StratifiedKFold(5, shuffle=True, random_state=42)
    top = [None] * len(val)
    for fold, (train, heldout) in enumerate(split.split(val, strata), 1):
        finetune(model, args.checkpoint, val_data, train, tokenizer, device, args,
                 f"Fold {fold}/5", 42 + fold)
        heldout_data = CandidateDataset([val[i] for i in heldout], tokenizer, args.max_length)
        candidates = []
        rank(model, heldout_data, tokenizer, device, args.batch_size,
             top_candidates=candidates)
        for index, group in zip(heldout, candidates, strict=True):
            top[index] = group
    if any(group is None for group in top):
        raise ValueError("Missing out-of-fold predictions")
    return top


def predict_test(rows, top, model, thresholds):
    groups = build_groups(rows, top)
    predictions = [(0.0, solve.NONE)] * len(rows)
    shortlist = []
    for index, (row, candidates) in enumerate(zip(rows, top, strict=True)):
        if accepted(row, candidates, thresholds):
            predictions[index] = (1.0, candidates[0][1])
            if len(candidates) > 1:
                shortlist.append(index)
    positions = predict_positions(model, groups, shortlist)
    for index, position in zip(shortlist, positions, strict=True):
        predictions[index] = (1.0, top[index][position][1])
    return predictions


def verify_source_fragments(rows, ranked):
    prices = 0
    for row, (_, price) in zip(rows, ranked, strict=True):
        if price == solve.NONE:
            continue
        messages = json.loads(row["payload"])
        if not price or not any(not msg["side"] and price in (msg.get("text") or "")
                                for msg in messages):
            raise ValueError(f"{row['chat_id']}: price is not a verbatim buyer fragment")
        prices += 1
    print(f"Verified {len(rows)} test predictions, including {prices} buyer fragments "
          f"and {len(rows) - prices} NONE", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(".tools/bert-experiment/model.safetensors"))
    parser.add_argument("--work-dir", type=Path, default=Path(".tools/bert-val-finetuned"))
    parser.add_argument("--output", type=Path, default=Path("answer_val_finetuned.csv"))
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if min(args.max_length, args.batch_size, args.threads) < 1:
        parser.error("max length, batch size and threads must be positive")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    torch.set_num_threads(args.threads)
    csv.field_size_limit(2**30)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    val, test = [solve.read_dialogs(args.data / f"{split}.csv") for split in ("val", "test")]
    val_ids = {row["chat_id"] for row in val}
    test_ids = {row["chat_id"] for row in test}
    if len(val_ids) != len(val) or len(test_ids) != len(test) or val_ids & test_ids:
        raise ValueError("Validation and test must have unique, disjoint chat IDs")
    model_kwargs = {"revision": REVISION} if args.model == MODEL else {}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **model_kwargs)
    val_data = CandidateDataset(val, tokenizer, args.max_length)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = AutoModel.from_pretrained(args.model, **model_kwargs)
    model = PriceBert(encoder, val_data.numbers).to(device)
    print(f"Preparing five held-out folds from {len(val)} validation chats on {device}", flush=True)

    top = out_of_fold_top(model, val, val_data, tokenizer, device, args)
    save_top(args.work_dir / "val-oof-top3.json", val, top)
    raw = [group[0] if group else (0.0, solve.NONE) for group in top]
    _, thresholds = solve.tune(val, raw)
    groups = build_groups(val, top)
    included = [i for i, row in enumerate(val) if accepted(row, top[i], thresholds)]
    reranker, count = fit(groups, included)
    reranker.save_model(str(args.work_dir / "reranker.cbm"))
    with (args.work_dir / "thresholds.json").open("w", encoding="utf-8") as file:
        json.dump(thresholds, file, indent=2)
    print(f"Fitted reranker on {count} groups with out-of-fold candidates. "
          f"Thresholds: {thresholds}", flush=True)

    finetune(model, args.checkpoint, val_data, range(len(val)), tokenizer, device, args,
             "Final RuBERT on all val", 42)
    test_data = CandidateDataset(test, tokenizer, args.max_length)
    test_top = []
    rank(model, test_data, tokenizer, device, args.batch_size, top_candidates=test_top)
    save_top(args.work_dir / "test-top3.json", test, test_top)
    save_model(model.cpu(), str(args.work_dir / "model.safetensors"))
    predictions = predict_test(test, test_top, reranker, thresholds)
    verify_source_fragments(test, predictions)
    solve.write_predictions(test, predictions, dict.fromkeys(solve.VERTICALS, .5), args.output)


if __name__ == "__main__":
    main()
