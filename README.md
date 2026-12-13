# IMDb sentiment generation with DPO

This project adapts GPT-2 Small to IMDb and compares three approaches to generating positive review continuations: an IMDb-fine-tuned reference model, supervised fine-tuning on preferred responses (Preferred-FT), and Direct Preference Optimization (DPO). SiEBERT scores candidate continuations to construct preference pairs. Evaluation uses held-out prompts, with DistilBERT as a second sentiment scorer and sequence-level forward KL to measure divergence from the reference. [Rafailov et al. (2023)](https://arxiv.org/abs/2305.18290)

## Project layout

| Path | Contents |
|---|---|
| [`main.py`](main.py) | Command-line entry point |
| [`dpo_imdb/`](dpo_imdb/) | Data preparation, preference construction, training objectives, evaluation, and runtime utilities |
| [`experiments/imdb/`](experiments/imdb/) | Experiment profiles, pipeline, and result exports |
| [`results/full/`](results/full/) | Archived results by seed and aggregate CSVs |
| [`tests/`](tests/) | CPU regression and integration tests |

## Run the experiments

Install PyTorch in your Python environment, then install the remaining dependencies from the project root. GPU experiments require a CUDA-enabled build of PyTorch 2.6 or later. [PyTorch installation instructions](https://pytorch.org/get-started/locally/)

```powershell
python -m pip install -r requirements.txt
python main.py --help
```

| Profile | Purpose | DPO beta values | Default training seeds |
|---|---|---|---|
| `smoke` | Small end-to-end GPU run | 0.1 | 42 |
| `small` | Reduced-data experiment | 0.05, 0.1, 0.5 | 42, 123, 456, 789, 2024 |
| `original` | Original full experiment | 0.05, 0.1, 0.5 | 42, 123, 456, 789, 2024 |
| `beta-extension` | Exploratory full experiment | 0.2, 0.3 | 42, 123, 456, 789, 2024 |

```powershell
python main.py --profile smoke
python main.py --profile original --output-dir runs
python main.py --profile beta-extension --output-dir runs
```

Both full profiles default to IMDb split seed `42`. Use the same output directory to reuse compatible reference checkpoints, preference pairs, and Preferred-FT runs. Pass `--seeds 42` to run a single training seed or `--betas` to select values from the chosen profile. Run artifacts are written under `runs/` by default.

## Result files

The [results directory](results/full/) contains the archived experiment CSVs. The [combined comparison](results/full/comparacion_cinco_semillas.csv) includes per-seed metrics, means, and sample standard deviations across all tested beta values.

## CPU checks

Run the numerical checks and the regression suite from the project root.

```powershell
python main.py --profile smoke --cpu-checks
python -m unittest -v tests.test_project_cpu
```

The tests use small fixtures to exercise the objectives, training, caching, and result exports. The full experiment profiles require a GPU.
