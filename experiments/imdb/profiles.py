"""IMDb experiment profiles and fingerprints from the archived runs."""

from copy import deepcopy
from dataclasses import dataclass


MODE_SETTINGS = {
    "full": dict(
        sft_train=2000,
        sft_validation=200,
        sft_max_length=128,
        sft_micro=8,
        sft_accum=2,
        pref_train=1000,
        pref_validation=100,
        max_new_tokens=48,
        min_reward_gap=0.1,
        generation_batch=16,
        pref_epochs=2,
        pref_micro=4,
        pref_accum=4,
        pref_max_length=64,
        betas=[0.05, 0.1, 0.5],
        test=100,
        eval_samples=3,
        min_pairs=200,
    ),
    "small": dict(
        sft_train=1000,
        sft_validation=100,
        sft_max_length=128,
        sft_micro=4,
        sft_accum=4,
        pref_train=400,
        pref_validation=50,
        max_new_tokens=32,
        min_reward_gap=0.1,
        generation_batch=16,
        pref_epochs=1,
        pref_micro=4,
        pref_accum=4,
        pref_max_length=64,
        betas=[0.05, 0.1, 0.5],
        test=50,
        eval_samples=2,
        min_pairs=80,
    ),
    "smoke": dict(
        sft_train=32,
        sft_validation=8,
        sft_max_length=64,
        sft_micro=2,
        sft_accum=2,
        pref_train=16,
        pref_validation=8,
        max_new_tokens=16,
        min_reward_gap=0.0,
        generation_batch=4,
        pref_epochs=1,
        pref_micro=2,
        pref_accum=2,
        pref_max_length=32,
        betas=[0.1],
        test=8,
        eval_samples=2,
        min_pairs=1,
    ),
}


BASE_SETTINGS = dict(
    lm="openai-community/gpt2",
    lm_revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
    dataset="stanfordnlp/imdb",
    dataset_revision="e6281661ce1c48d982bc483cf8a173c1bbeb5d31",
    primary="siebert/sentiment-roberta-large-english",
    primary_revision="74cea614e245b0832c770ec9aa51bd58df965b9c",
    secondary="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    secondary_revision="714eb0fa89d2f80546fda750413ed43d93601a13",
    sft_epochs=1,
    sft_lr=5e-5,
    pref_lr=1e-5,
    weight_decay=0.01,
    warmup_fraction=0.05,
    clip_norm=1.0,
    amp_init_scale=128.0,
    amp_max_retries=12,
    prompt_tokens=8,
    initial_candidates=2,
    extra_candidates=2,
    pref_temperature=0.9,
    pref_top_p=0.95,
    eval_temperature=1.0,
    eval_top_p=1.0,
    allow_lower_gap=True,
    fallback_reward_gap=0.05,
    classifier_batch=16,
    scoring_batch=16,
    bootstrap_replicates=2000,
    bootstrap_seed=4207,
    initial_score_atol_per_token=0.02,
    initial_dpo_loss_atol=0.025,
    fp32_score_atol_per_token=0.0001,
    attention="sdpa",
    precision={
        "parameters": "float32",
        "optimizer": "float32",
        "training": "cuda-float16 AMP",
        "preference_scoring": "cuda-float16 AMP",
        "evaluation": "float32",
        "cross_entropy": "float32",
    },
    normalization="HTML unescape, NFKC, replace HTML breaks, collapse whitespace and casefold for deduplication",
)


PHASES = {
    "splits",
    "reference",
    "candidates",
    "oracle",
    "pairs",
    "reference_scores",
    "sanity",
    "train",
    "generate",
    "evaluation_reference",
    "evaluation_rewards",
    "test_pairs",
    "test_scores",
    "report",
}

FULL_SEEDS = (42, 123, 456, 789, 2024)
ORIGINAL_SPLIT_SEED = 42


@dataclass(frozen=True)
class Profile:
    mode: str
    betas: tuple[float, ...]
    seeds: tuple[int, ...]
    exploratory: bool = False


PROFILES = {
    "smoke": Profile("smoke", (0.1,), (42,)),
    "small": Profile("small", (0.05, 0.1, 0.5), FULL_SEEDS),
    "original": Profile("full", (0.05, 0.1, 0.5), FULL_SEEDS),
    "beta-extension": Profile("full", (0.2, 0.3), FULL_SEEDS, exploratory=True),
}


def build_config(mode: str, seed: int, split_seed: int = ORIGINAL_SPLIT_SEED) -> dict:
    """Keep the original base grid in the cache fingerprint across both full profiles."""
    config = dict(
        schema=2, mode=mode, seed=seed, **deepcopy(MODE_SETTINGS[mode]), **deepcopy(BASE_SETTINGS)
    )
    if seed != split_seed:
        config["split_seed"] = split_seed
    return config


# Fingerprints from the five archived full runs


ORIGINAL_FULL_RUNS = {
    42: dict(
        split_id="7baddcad82eb634c0d5a088da6a44bb603865f8037ad199e10c6703cc88d30e2",
        reference_id="f9e314154a22e639481aecd90f7278b612a6954710fb1ed2213a70f8ef7f1e0b",
        pair_set_id="e3af4a289d687c611dbf2388c2ae8a89f163bb8e43bfcfc0014857ec9b9a59be",
        preferred_ft_id="f39ccbfd13a34cc6b76010e1ff9dcdc8d040443518b5bb803523dfe32afa79d4",
    ),
    123: dict(
        split_id="7baddcad82eb634c0d5a088da6a44bb603865f8037ad199e10c6703cc88d30e2",
        reference_id="624fc15699673e87c3fb6348df33a41c42e23cf9d54feed3d85d813640f01cd0",
        pair_set_id="0a8411a264cc3d06e9e7b54187eee6781d10735f5116450e6b0ff97cbf33a739",
        preferred_ft_id="6158f5f1d45a77d1bbd0ee019e2066fc81fbec6e585392b5d6530256eedb29d4",
    ),
    456: dict(
        split_id="7baddcad82eb634c0d5a088da6a44bb603865f8037ad199e10c6703cc88d30e2",
        reference_id="f537fccc3edfe160c4b1dc584bbcd46235ee0025bfdeee3ef3431c72aae4822d",
        pair_set_id="cbab5341dd26d8bc36296f5a5e131cfc320e02bd645947c95772d2ee5f201947",
        preferred_ft_id="148e75f61b51af361a89d09f565bd0842f992f5f4e0919a331db9c1a4f91efa0",
    ),
    789: dict(
        split_id="7baddcad82eb634c0d5a088da6a44bb603865f8037ad199e10c6703cc88d30e2",
        reference_id="358f38fc9019ba95fbffed5da1fc71dcece754e5155289fc7efb0d9096e938d6",
        pair_set_id="f942d9919a1bbce6c601b5a9573a6ef9ca49ee0854334325c8cf1cb9c4eba0e6",
        preferred_ft_id="7a129cae0927f9dfe5e4c8058afe0fe08c193864b5b50ea376a132285d574c96",
    ),
    2024: dict(
        split_id="7baddcad82eb634c0d5a088da6a44bb603865f8037ad199e10c6703cc88d30e2",
        reference_id="b519df29b1d9482fb080f1f13ed786e0b93a44cb54272be7dcf0a39ba0f7c1dd",
        pair_set_id="c6f6fbcdbc9728be021bd5424a440da9176416256062af681f694d865e30fd3b",
        preferred_ft_id="ffdac05ba4495f328037d2f686501df5e3f32e14830beb9c7f6c7d7265d40d39",
    ),
}
