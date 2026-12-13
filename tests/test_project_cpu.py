"""Offline parity and caching checks for the modular IMDb experiment."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from tests.fixtures import make_model_fixtures, reviews

import torch

from dpo_imdb.runtime import RunContext, capture_environment, configuration_id, read_json
from dpo_imdb.training import new_optimizer, optimizer_update
from experiments.imdb import pipeline, reporting
from experiments.imdb.pipeline import run_seed, run_seed_sweep
from experiments.imdb.profiles import (
    FULL_SEEDS,
    MODE_SETTINGS,
    ORIGINAL_FULL_RUNS,
    PROFILES,
    build_config,
)


class ProjectCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="dpo-project-test-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.device = torch.device("cpu")
        cls.environment = capture_environment(cls.device)
        original_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, original_threads)
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.fixtures = make_model_fixtures(cls.root)
        cls.dataset = (reviews(0, 100), reviews(96, 150))

    def context(self, profile_name, seed=42):
        profile = PROFILES[profile_name]
        settings = build_config(profile.mode, seed)
        settings.update(**MODE_SETTINGS["smoke"], **self.fixtures, dataset="offline-fixture")
        settings["betas"] = list(
            PROFILES["original" if profile.mode == "full" else profile_name].betas
        )
        return RunContext(
            settings,
            self.device,
            {**self.environment, "seed": seed},
            configuration_id(settings, self.environment),
            profile.betas,
            profile.exploratory,
        )

    def test_archived_fingerprints_and_cache_namespaces(self):
        self.assertEqual(PROFILES["original"].betas, (0.05, 0.1, 0.5))
        self.assertEqual(PROFILES["beta-extension"].betas, (0.2, 0.3))
        self.assertEqual(PROFILES["beta-extension"].seeds, FULL_SEEDS)
        root = Path(__file__).resolve().parents[1] / "results" / "full"
        archives = {
            seed: root / f"seed_{seed}" / f"dpo_imdb_full_seed_{seed}_results.zip"
            for seed in FULL_SEEDS
        }
        local_archives = {seed: path for seed, path in archives.items() if path.is_file()}
        if not local_archives:
            self.skipTest("Original result ZIPs are kept locally.")
        for seed, path in local_archives.items():
            with self.subTest(seed=seed), ZipFile(path) as archive:
                config = json.loads(archive.read("config.json"))
                original_env = json.loads(archive.read("environment.json"))
                baseline = json.loads(archive.read("run_metadata.json"))["training"][
                    "preferred_ft"
                ]["details"]
                self.assertEqual(
                    configuration_id(build_config("full", seed), original_env), config["config_id"]
                )
                self.assertEqual(
                    ORIGINAL_FULL_RUNS[seed],
                    {
                        "split_id": config["split_id"],
                        "reference_id": baseline["starting_checkpoint_id"],
                        "pair_set_id": baseline["pair_set_id"],
                        "preferred_ft_id": baseline["checkpoint_id"],
                    },
                )

    def test_smoke_exports_and_resumes(self):
        ctx = self.context("smoke")
        with patch("dpo_imdb.data.load_dataset", return_value=self.dataset), redirect_stdout(
            io.StringIO()
        ):
            modular = run_seed(ctx, self.root / "module")
            continued = run_seed_sweep(self.root / "module", [ctx])
        self.assertEqual(continued[0]["export_meta"], modular["export_meta"])
        self.assertTrue((self.root / "module" / "dpo_imdb_smoke_seeds_42_summary.csv").is_file())
        with ZipFile(modular["archive"]) as archive:
            self.assertIsNone(archive.testzip())
            self.assertIn("figures/reward_kl.pdf", archive.namelist())
            summary = json.loads(archive.read("results/summary.json"))
            self.assertEqual(
                [row["run_id"] for row in summary], ["reference", "preferred_ft", "dpo_beta_0.1"]
            )

    def test_extension_preserves_original_results_and_reuses_baselines(self):
        ctx = self.context("original", seed=123)
        base = self.root / "extension"
        with patch("dpo_imdb.data.load_dataset", return_value=self.dataset), redirect_stdout(
            io.StringIO()
        ):
            original = run_seed(ctx, base)
            old_meta = read_json(original["output"] / "run_metadata.json")
            preferred = old_meta["training"]["preferred_ft"]["details"]
            fingerprints = {
                123: dict(
                    split_id=original["split_id"],
                    reference_id=preferred["starting_checkpoint_id"],
                    pair_set_id=preferred["pair_set_id"],
                    preferred_ft_id=preferred["checkpoint_id"],
                )
            }
            next_ctx = replace(ctx, betas=PROFILES["beta-extension"].betas, exploratory=True)
            with patch.object(reporting, "ORIGINAL_FULL_RUNS", fingerprints), patch.object(
                pipeline, "run_training", wraps=pipeline.run_training
            ) as trainer:
                extension = run_seed(next_ctx, base)
        self.assertEqual(
            [(call.args[2], call.args[3]) for call in trainer.call_args_list],
            [("dpo", 0.2), ("dpo", 0.3)],
        )
        self.assertEqual(
            extension["archive"].name, "dpo_imdb_full_beta_extension_seed_123_results.zip"
        )
        self.assertEqual(extension["reference_path"], original["reference_path"])
        self.assertEqual(read_json(original["output"] / "run_metadata.json"), old_meta)
        new_meta = read_json(extension["output"] / "run_metadata.json")
        self.assertTrue(all(new_meta["comparison_to_original_full"]["matches"].values()))

    def test_scaled_overflow_retries_without_advancing_schedule(self):
        ctx = self.context("smoke")
        model = torch.nn.Linear(1, 1, bias=False)
        optimizer, scheduler, _, _ = new_optimizer(ctx, model, 1e-3, 1)
        scaler = torch.amp.GradScaler("cpu", init_scale=128.0)
        before = model.weight.detach().clone()

        def overflow(grad):
            return torch.full_like(grad, float("inf")) if scaler.get_scale() > 32 else grad

        with model.weight.register_hook(overflow), redirect_stdout(io.StringIO()):
            _, _, retries = optimizer_update(
                ctx,
                model,
                [1.0, 2.0],
                lambda batch: (model.weight.sum() * batch[0], {}),
                len,
                1,
                optimizer,
                scheduler,
                scaler,
            )
        self.assertEqual(retries, 2)
        self.assertEqual(scheduler.last_epoch, 1)
        self.assertEqual(optimizer.state[model.weight]["step"].item(), 1)
        self.assertFalse(torch.equal(model.weight, before))


if __name__ == "__main__":
    unittest.main()
