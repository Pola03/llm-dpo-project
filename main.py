"""Command-line entry point for the archived IMDb experiment profiles."""

import argparse
import os
import sys
from importlib.metadata import version
from pathlib import Path

from experiments.imdb.profiles import ORIGINAL_SPLIT_SEED, PHASES, PROFILES, build_config


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the IMDb DPO experiment with an explicit profile."
    )
    parser.add_argument("--profile", choices=PROFILES, default="beta-extension")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("runs"), help="Base directory for run artifacts."
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", help="Override the profile's training seeds."
    )
    parser.add_argument("--split-seed", type=int, default=ORIGINAL_SPLIT_SEED)
    parser.add_argument(
        "--betas", type=float, nargs="+", help="Select a subset of the profile's DPO betas."
    )
    parser.add_argument("--rerun-phase", action="append", choices=sorted(PHASES), default=[])
    parser.add_argument(
        "--force-overwrite",
        action="store_true",
        help="Allow replacing verified stages selected for rerun.",
    )
    parser.add_argument(
        "--cpu-checks",
        action="store_true",
        help="Run numerical checks in CPU with tiny synthetic models.",
    )
    args = parser.parse_args(argv)

    profile = PROFILES[args.profile]
    seeds = tuple(args.seeds or profile.seeds)
    if len(set(seeds)) != len(seeds) or not all(
        0 <= seed < 2**32 for seed in (*seeds, args.split_seed)
    ):
        parser.error(
            "Use distinct training seeds and integers between 0 and 2**32 - 1 for all seeds."
        )
    if args.betas is not None and not set(args.betas) <= set(profile.betas):
        parser.error(f"Select beta values from {profile.betas} for this profile.")
    betas = tuple(beta for beta in profile.betas if args.betas is None or beta in args.betas)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")

    import torch
    from packaging.version import Version

    from dpo_imdb.evaluation import cpu_sanity
    from dpo_imdb.runtime import RunContext, capture_environment, configuration_id

    if not args.cpu_checks and not torch.cuda.is_available():
        parser.error(
            "The IMDb experiment requires CUDA. Use --cpu-checks for the local numerical tests."
        )
    if not args.cpu_checks and Version(version("torch")) < Version("2.6"):
        parser.error("Use a CUDA-enabled PyTorch 2.6 or later install for SiEBERT.")

    device = torch.device("cpu" if args.cpu_checks else "cuda")
    environment = capture_environment(device)
    contexts = []
    for seed in seeds:
        config = build_config(profile.mode, seed, args.split_seed)
        contexts.append(
            RunContext(
                config,
                device,
                {**environment, "seed": seed},
                configuration_id(config, environment),
                betas,
                exploratory=profile.exploratory,
                rerun_phases=frozenset(args.rerun_phase),
                force_overwrite=args.force_overwrite,
            )
        )

    cpu_sanity(contexts[0])
    if not args.cpu_checks:
        from experiments.imdb.pipeline import run_seed_sweep

        run_seed_sweep(args.output_dir, contexts)


if __name__ == "__main__":
    main(sys.argv[1:] or ["--help"])
