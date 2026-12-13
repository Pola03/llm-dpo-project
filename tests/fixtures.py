"""Offline data and model fixtures for the CPU tests."""

import os

# The tests replace the public models and data with local fixtures before running the pipeline.
os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    HF_HUB_OFFLINE="1",
    HF_DATASETS_OFFLINE="1",
    USE_TF="0",
    USE_FLAX="0",
    MPLBACKEND="Agg",
)

from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    DistilBertConfig,
    DistilBertForSequenceClassification,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
    RobertaConfig,
    RobertaForSequenceClassification,
)


def make_model_fixtures(root):
    words = [
        "<eos>",
        "<unk>",
        "review",
        "was",
        "really",
        "good",
        "bad",
        "movie",
        "the",
        "acting",
        "great",
    ]
    vocab = {word: i for i, word in enumerate(words + [f"id{i}" for i in range(160)])}
    tokenizer_backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer_backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_backend,
        eos_token="<eos>",
        unk_token="<unk>",
        pad_token="<eos>",
        model_max_length=128,
        model_input_names=["input_ids", "attention_mask"],
    )
    labels = {0: "POSITIVE", 1: "NEGATIVE"}
    models = {
        "lm": GPT2LMHeadModel(
            GPT2Config(
                vocab_size=len(vocab),
                n_positions=128,
                n_embd=16,
                n_layer=1,
                n_head=2,
                eos_token_id=0,
                pad_token_id=0,
                bos_token_id=0,
            )
        ),
        "primary": RobertaForSequenceClassification(
            RobertaConfig(
                vocab_size=len(vocab),
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
                max_position_embeddings=66,
                pad_token_id=0,
                id2label=labels,
            )
        ),
        "secondary": DistilBertForSequenceClassification(
            DistilBertConfig(
                vocab_size=len(vocab),
                dim=16,
                n_layers=1,
                n_heads=2,
                hidden_dim=32,
                max_position_embeddings=64,
                pad_token_id=0,
                id2label=labels,
            )
        ),
    }
    for name, model in models.items():
        path = root / name
        model.save_pretrained(path, safe_serialization=name != "primary")
        tokenizer.save_pretrained(path)
    return {name: str(root / name) for name in models}


def reviews(start, stop):
    ids = list(range(start, stop))
    texts = [f"id{i} the acting was really good the movie was really great" for i in ids]
    return Dataset.from_dict(
        {"text": texts + [texts[0].upper() + "  "], "label": [i % 2 for i in ids] + [start % 2]}
    )
