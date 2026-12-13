"""IMDb splits and GPT-2 token batches."""

import html
import re
import unicodedata

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from dpo_imdb.runtime import digest, write_json


SPLIT_KEYS = ("sft_train", "sft_validation", "pref_train", "pref_validation", "test")


def normalize_review(text):
    text = unicodedata.normalize("NFKC", html.unescape(text))
    return " ".join(re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE).casefold().split())


def sft_tokens(ids, limit, eos):
    return [*ids, eos] if len(ids) < limit else ids[:limit]


def decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def build_splits(ctx, train, test, tokenizer):
    seen_reviews, seen_prompts = set(), set()
    rng = np.random.default_rng(ctx.config.get("split_seed", ctx.config["seed"]))
    permutations = {"train": rng.permutation(len(train)), "test": rng.permutation(len(test))}
    manifest = {}
    for split in SPLIT_KEYS:
        source = "test" if split == "test" else "train"
        data = test if source == "test" else train
        is_sft = split.startswith("sft")
        result, counts = [], [0, 0]
        targets = [ctx.config[split] // 2, ctx.config[split] - ctx.config[split] // 2]
        for index in permutations[source]:
            index = int(index)
            item = data[index]
            label = int(item["label"])
            if counts[label] >= targets[label]:
                continue
            normalized = normalize_review(item["text"])
            review_hash = digest(normalized)
            if not normalized or review_hash in seen_reviews:
                continue
            ids = tokenizer(
                item["text"],
                add_special_tokens=False,
                truncation=True,
                max_length=max(
                    ctx.config["prompt_tokens"], ctx.config["sft_max_length"] if is_sft else 0
                )
                + 1,
            )["input_ids"]
            if len(ids) <= ctx.config["prompt_tokens"]:
                continue
            row = dict(
                source_review_id=f"{source}:{index}",
                dataset_split=source,
                dataset_index=index,
                label=label,
                review_hash=review_hash,
            )
            if is_sft:
                row["input_ids"] = sft_tokens(
                    ids, ctx.config["sft_max_length"], tokenizer.eos_token_id
                )
            else:
                prefix = tuple(ids[: ctx.config["prompt_tokens"]])
                if prefix in seen_prompts:
                    continue
                seen_prompts.add(prefix)
                row.update(prompt_ids=list(prefix), prompt=decode(tokenizer, prefix))
            seen_reviews.add(review_hash)
            counts[label] += 1
            result.append(row)
            if counts == targets:
                break
        if counts != targets:
            raise ValueError(
                f"Cannot fill balanced split {split}: obtained {counts}, expected {targets}."
            )
        manifest[split] = result
    return manifest


def check_splits(ctx, manifest):
    seen_ids, seen_reviews, seen_prompts = set(), set(), set()
    for split in SPLIT_KEYS:
        rows = manifest[split]
        assert (
            len(rows) == ctx.config[split]
            and sum(row["label"] for row in rows) == (len(rows) + 1) // 2
        )
        for row in rows:
            assert row["dataset_split"] == ("test" if split == "test" else "train")
            assert row["source_review_id"] == f"{row['dataset_split']}:{row['dataset_index']}"
            assert (
                row["source_review_id"] not in seen_ids and row["review_hash"] not in seen_reviews
            )
            seen_ids.add(row["source_review_id"])
            seen_reviews.add(row["review_hash"])
            if "prompt_ids" in row:
                prefix = tuple(row["prompt_ids"])
                assert len(prefix) == ctx.config["prompt_tokens"] and prefix not in seen_prompts
                seen_prompts.add(prefix)


def tokenizer_from(ctx, path=None):
    kwargs = (
        {"local_files_only": True}
        if path
        else {"revision": ctx.config["lm_revision"], "token": False}
    )
    tokenizer = AutoTokenizer.from_pretrained(path or ctx.config["lm"], **kwargs)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def prepare_splits(ctx, work):
    train, test = load_dataset(
        ctx.config["dataset"],
        "plain_text",
        split=["train", "test"],
        revision=ctx.config["dataset_revision"],
        token=False,
    )
    manifest = build_splits(ctx, train, test, tokenizer_from(ctx))
    check_splits(ctx, manifest)
    write_json(work / "split_manifest.json", manifest)
    provenance = {
        name: {
            "fingerprint": data._fingerprint,
            "version": str(data.info.version),
            "rows": len(data),
        }
        for name, data in (("train", train), ("test", test))
    }
    write_json(work / "dataset_metadata.json", provenance)
    return {"counts": {split: len(rows) for split, rows in manifest.items()}, "dataset": provenance}


def collate(ctx, examples, pad_id, limit):
    """Right-pad (tokens, first_scored_token) rows without altering stored token IDs."""
    width = max(len(ids) for ids, _ in examples)
    if width > limit:
        raise ValueError(f"Sequence length {width} exceeds {limit}.")
    shape = (len(examples), width)
    ids = torch.full(shape, pad_id, dtype=torch.long)
    attention = torch.zeros(shape, dtype=torch.bool)
    response = torch.zeros(shape, dtype=torch.bool)
    for row, (tokens, boundary) in enumerate(examples):
        assert 1 <= boundary < len(tokens)
        ids[row, : len(tokens)] = torch.tensor(tokens)
        attention[row, : len(tokens)] = True
        response[row, boundary : len(tokens)] = True
    return tuple(t.to(ctx.device) for t in (ids, attention, response))


def left_pad(ctx, prompts, pad_id):
    width = max(map(len, prompts))
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    attention = torch.zeros_like(ids)
    for row, prompt in enumerate(prompts):
        assert prompt
        ids[row, -len(prompt) :] = torch.tensor(prompt)
        attention[row, -len(prompt) :] = 1
    return ids.to(ctx.device), attention.to(ctx.device)


def index_by(rows, key):
    index = {row[key]: row for row in rows}
    assert len(index) == len(rows), f"Duplicate {key}"
    return index


def join_on(rows, scores, key):
    index = index_by(scores, key)
    assert set(index_by(rows, key)) == set(index), f"Score coverage mismatch for {key}"
    return [{**row, **index[row[key]]} for row in rows]
