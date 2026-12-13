import argparse
import csv
import json
import random
from pathlib import Path

import torch
from safetensors.torch import load_model, save_model
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import solve
from classifier_experiment import compare, load_spans, report_coverage


MODEL = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0"
VERTICAL_IDS = {vertical: index for index, vertical in enumerate(solve.VERTICALS)}


class CandidateDataset:
    def __init__(self, rows, tokenizer, max_length, dataset=None, buyer_only=False, history=1):
        if dataset is None:
            dataset = solve.build(rows, include_bert_context=True, buyer_only=buyer_only,
                                  bert_history=history)
        features, labels, self.fragments, self.offsets = dataset
        pairs = [feature[-1] for feature in features]
        self.encoded = tokenizer(
            [focus for focus, _ in pairs], [context for _, context in pairs],
            truncation=True, max_length=max_length,
        )
        self.numbers = torch.tensor(
            [feature[solve.CATEGORICAL_FEATURE_COUNT:-1] for feature in features],
            dtype=torch.float32,
        )
        self.labels = torch.tensor(labels, dtype=torch.bool)
        self.verticals = torch.tensor([VERTICAL_IDS[row["vertical"]] for row in rows])
        self.is_none = [row.get("target") == solve.NONE for row in rows]
        self.eligible = []
        self.sizes = []
        self.lengths = [len(tokens) for tokens in self.encoded["input_ids"]]
        for group, (start, end) in enumerate(zip(self.offsets, self.offsets[1:])):
            size = end - start
            self.sizes.append(size)
            if size and (self.is_none[group] or any(labels[start:end])):
                self.eligible.append(group)

    def batch(self, indices, tokenizer, device):
        tokens = [
            {name: values[index] for name, values in self.encoded.items()}
            for index in indices
        ]
        encoded = tokenizer.pad(tokens, padding=True, return_tensors="pt").to(device)
        return encoded, self.numbers[indices].to(device)


class PriceBert(nn.Module):
    def __init__(self, encoder, numbers):
        super().__init__()
        self.encoder = encoder
        self.encoder.embeddings.word_embeddings.requires_grad_(False)
        self.register_buffer("center", numbers.mean(dim=0))
        self.register_buffer("scale", numbers.std(dim=0, unbiased=False).clamp(min=.1))
        width = encoder.config.hidden_size
        self.output = nn.Sequential(
            nn.Dropout(.10),
            nn.Linear(width + numbers.shape[1], 96),
            nn.GELU(),
            nn.Dropout(.10),
            nn.Linear(96, 1),
        )
        self.none = nn.Parameter(torch.zeros(len(VERTICAL_IDS)))

    def forward(self, encoded, numbers):
        context = self.encoder(**encoded).last_hidden_state[:, 0]
        metadata = ((numbers - self.center) / self.scale).clamp(-8, 8)
        return self.output(torch.cat((context, metadata), dim=1)).squeeze(1)


def training_batches(data, limit, seed, allowed_groups=None):
    rng = random.Random(seed)
    if allowed_groups is None:
        groups = list(data.eligible)
    else:
        allowed = set(allowed_groups)
        groups = [group for group in data.eligible if group in allowed]
    rng.shuffle(groups)
    batches = []
    for offset in range(0, len(groups), 256):
        section = groups[offset:offset + 256]
        section.sort(key=lambda i: max(data.lengths[data.offsets[i]:data.offsets[i + 1]]))
        pending, count = [], 0
        for group in section:
            size = data.sizes[group]
            if pending and count + size > limit:
                batches.append(pending)
                pending, count = [], 0
            pending.append(group)
            count += size
        if pending:
            batches.append(pending)
    rng.shuffle(batches)
    return batches


def group_loss(model, data, groups, tokenizer, device, weights=None):
    indices = [index for group in groups
               for index in range(data.offsets[group], data.offsets[group + 1])]
    scores = model(*data.batch(indices, tokenizer, device))
    return listwise_loss(scores, model.none, data, groups, indices, weights)


def listwise_loss(scores, none_logits, data, groups, indices, weights=None):
    device = scores.device
    sizes = [data.sizes[group] for group in groups]
    same_price = data.labels[indices].to(device)
    positive = scores.masked_fill(~same_price, -torch.inf)
    candidates = pad_sequence(scores.split(sizes), batch_first=True, padding_value=-torch.inf)
    gold = pad_sequence(positive.split(sizes), batch_first=True, padding_value=-torch.inf)
    none_score = none_logits[data.verticals[groups].to(device)].unsqueeze(1)
    is_none = torch.tensor([data.is_none[group] for group in groups], device=device).unsqueeze(1)
    all_scores = torch.cat((none_score, candidates), dim=1)
    gold_scores = torch.cat((none_score.masked_fill(~is_none, -torch.inf), gold), dim=1)
    losses = all_scores.logsumexp(dim=1) - gold_scores.logsumexp(dim=1)
    if weights is None:
        return losses.mean()
    batch_weights = weights[groups].to(device)
    return (losses * batch_weights).sum() / batch_weights.sum()


@torch.inference_mode()
def score_candidates(model, data, tokenizer, device, batch_size):
    model.eval()
    scores = torch.empty(len(data.fragments))
    ordered = sorted(range(len(scores)), key=data.lengths.__getitem__)
    for offset in range(0, len(scores), batch_size):
        indices = ordered[offset:offset + batch_size]
        scores[indices] = model(*data.batch(indices, tokenizer, device)).cpu()
    return scores


@torch.inference_mode()
def rank(model, data, tokenizer, device, batch_size, details=None, top_candidates=None):
    scores = score_candidates(model, data, tokenizer, device, batch_size)
    return rank_logits(scores, model.none.cpu(), data, details, top_candidates)


def rank_logits(scores, none_logits, data, details=None, top_candidates=None):
    ranked = []
    for group, (start, end) in enumerate(zip(data.offsets, data.offsets[1:])):
        if start == end:
            ranked.append((0.0, solve.NONE))
            if details is not None:
                details.append((1.0, 0.0))
            if top_candidates is not None:
                top_candidates.append([])
            continue
        none_score = none_logits[data.verticals[group].item()].reshape(1)
        probabilities = torch.cat((scores[start:end], none_score)).softmax(dim=0).tolist()
        by_fragment = {}
        for fragment, probability in zip(data.fragments[start:end], probabilities):
            by_fragment[fragment] = by_fragment.get(fragment, 0.0) + probability
        best = max(by_fragment, key=by_fragment.__getitem__)
        ranked.append((by_fragment[best], best))
        if top_candidates is not None:
            ordered_prices = sorted(by_fragment, key=by_fragment.__getitem__, reverse=True)
            top_candidates.append([(by_fragment[fragment], fragment)
                                   for fragment in ordered_prices[:3]])
        if details is not None:
            runner_up = max((value for fragment, value in by_fragment.items()
                             if fragment != best), default=0.0)
            details.append((probabilities[-1], runner_up))
    return ranked


def write_test(model, args, val, ranked, tokenizer, device):
    _, thresholds = solve.tune(val, ranked)
    test = solve.read_dialogs(args.data / "test.csv")
    test_data = CandidateDataset(test, tokenizer, args.max_length, buyer_only=args.buyer_only,
                                 history=args.history)
    predictions = rank(model, test_data, tokenizer, device, args.batch_size)
    solve.write_predictions(test, predictions, thresholds, args.output)


def save_top(path, rows, top):
    with path.open("w", encoding="utf-8") as file:
        json.dump({row["chat_id"]: candidates
                   for row, candidates in zip(rows, top, strict=True)}, file, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--catboost", type=Path)
    parser.add_argument("--work-dir", type=Path, default=Path(".tools/bert-experiment"))
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a trained RuBERT checkpoint")
    parser.add_argument("--ner-spans", type=Path,
                        help="Also evaluate saved GLiNER candidates for every validation chat")
    parser.add_argument("--score-details", type=Path,
                        help="Export validation scores including NONE and runner-up probabilities")
    parser.add_argument("--top-candidates", type=Path,
                        help="Export the top three distinct price fragments per validation chat")
    parser.add_argument("--top-test-candidates", type=Path,
                        help="Export the top three distinct price fragments per test chat")
    parser.add_argument("--buyer-only", action="store_true",
                        help="Remove seller messages from both text and derived features")
    parser.add_argument("--output", type=Path, help="Also write test predictions to this CSV")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--history", type=int, default=1,
                        help="Maximum number of prior messages in the text context")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_length, args.threads, args.history) < 1:
        parser.error("epochs, batch size, max length, threads and history must be positive")
    if any((args.ner_spans, args.score_details, args.top_test_candidates)) and not args.checkpoint:
        parser.error("--ner-spans, --score-details and --top-test-candidates require --checkpoint")
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    csv.field_size_limit(2**30)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    val = solve.read_dialogs(args.data / "val.csv")
    model_kwargs = {"revision": REVISION} if args.model == MODEL else {}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **model_kwargs)
    context = ("buyer only" if args.buyer_only else "both sides") + f", history={args.history}"
    print(f"Context: {context}", flush=True)
    if args.checkpoint:
        val_data = CandidateDataset(val, tokenizer, args.max_length, buyer_only=args.buyer_only,
                                    history=args.history)
        encoder = AutoModel.from_pretrained(args.model, **model_kwargs)
        model = PriceBert(encoder, val_data.numbers)
        load_model(model, str(args.checkpoint))
        model.to(device)
        details = [] if args.score_details else None
        top = [] if args.top_candidates else None
        ranked = rank(model, val_data, tokenizer, device, args.batch_size, details, top)
        compare(f"Regex + restored RuBERT ({context})", val, ranked)
        if args.score_details:
            with args.score_details.open("w", encoding="utf-8") as file:
                json.dump({row["chat_id"]: [*result, *detail]
                           for row, result, detail in zip(val, ranked, details, strict=True)},
                          file, ensure_ascii=False)
        if args.top_candidates:
            save_top(args.top_candidates, val, top)
        if args.top_test_candidates:
            test = solve.read_dialogs(args.data / "test.csv")
            test_data = CandidateDataset(test, tokenizer, args.max_length, buyer_only=args.buyer_only,
                                         history=args.history)
            test_top = []
            rank(model, test_data, tokenizer, device, args.batch_size, top_candidates=test_top)
            save_top(args.top_test_candidates, test, test_top)
        if args.ner_spans:
            spans = load_spans(args.ner_spans)
            if spans.keys() != {row["chat_id"] for row in val}:
                raise ValueError("GLiNER offsets must cover every validation chat ID")
            for name, include_regex in (("GLiNER", False), ("Regex + GLiNER", True)):
                dataset = solve.build(val, spans, include_regex=include_regex,
                                      include_bert_context=True, buyer_only=args.buyer_only,
                                      bert_history=args.history)
                report_coverage(name, val, dataset)
                candidate_data = CandidateDataset(val, tokenizer, args.max_length, dataset)
                candidate_ranked = rank(model, candidate_data, tokenizer, device, args.batch_size)
                compare(f"{name} + restored RuBERT", val, candidate_ranked)
        if args.output:
            write_test(model, args, val, ranked, tokenizer, device)
        return

    train = solve.read_dialogs(args.data / "train.csv")
    print(f"Tokenizing {len(train)} train and {len(val)} validation chats on {device}", flush=True)
    train_data = CandidateDataset(train, tokenizer, args.max_length, buyer_only=args.buyer_only,
                                  history=args.history)
    val_data = CandidateDataset(val, tokenizer, args.max_length, buyer_only=args.buyer_only,
                                history=args.history)
    print(f"Candidates: train={len(train_data.fragments)}, val={len(val_data.fragments)}. "
          f"Trainable dialogue groups={len(train_data.eligible)}", flush=True)
    tree = (solve.CatBoostClassifier().load_model(str(args.catboost)) if args.catboost
            else solve.train_classifier(solve.build(train)))
    compare("Regex + CatBoost", val, solve.best_candidates(tree, solve.build(val)))

    encoder = AutoModel.from_pretrained(args.model, **model_kwargs)
    model = PriceBert(encoder, train_data.numbers).to(device)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": 8e-5},
        {"params": [*model.output.parameters(), model.none], "lr": 8e-4},
    ])
    epochs = [training_batches(train_data, args.batch_size, 42 + epoch)
              for epoch in range(args.epochs)]
    steps = sum(map(len, epochs))
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, steps // 16), steps)
    for epoch, batches in enumerate(epochs, 1):
        model.train()
        accumulated = 0.0
        for step, groups in enumerate(batches, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = group_loss(model, train_data, groups, tokenizer, device)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            accumulated += loss.item()
            if step == 1 or step % 100 == 0 or step == len(batches):
                print(f"Epoch {epoch}/{args.epochs}, step {step}/{len(batches)}, "
                      f"mean loss={accumulated / step:.4f}", flush=True)
        top = [] if args.top_candidates and epoch == args.epochs else None
        ranked = rank(model, val_data, tokenizer, device, args.batch_size, top_candidates=top)
        compare(f"Regex + RuBERT ({context}) epoch {epoch}", val, ranked)
        if top is not None:
            save_top(args.top_candidates, val, top)

    save_model(model, str(args.work_dir / "model.safetensors"))
    with (args.work_dir / "val-ranked.json").open("w", encoding="utf-8") as file:
        json.dump({row["chat_id"]: result for row, result in zip(val, ranked, strict=True)},
                  file, ensure_ascii=False)
    print(f"Saved final model and validation predictions to {args.work_dir}", flush=True)
    if args.output:
        write_test(model, args, val, ranked, tokenizer, device)


if __name__ == "__main__":
    main()
