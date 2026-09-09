# Evolutionary HPO for CIFAR-10 — Project Guide

## What This Project Is

Thesis project: **"Hyperparameter Optimization of Neural Networks using Evolutionary Algorithms"**
**Student:** Muhammad Noman — NUST MISIS, MIVT-24-6A
**Supervisor:** Ефременко Дмитрий Сергеевич

Implements GA and Differential Evolution (DE) to search hyperparameters of a CNN trained on CIFAR-10.
Compared against Random Search (RS) as a baseline.
PSO and Bayesian Optimization results come from a separate older project.

---

## Important Paths (read this before touching either project)

Two separate git repositories live side by side on this machine. Mixing
them up wastes work — the most common mistake is editing the stale `BBO-main/`
copy instead of the real publication working directory below.

| What | Path | Notes |
|---|---|---|
| **This repo** (thesis CIFAR-10 code + this CLAUDE.md) | `/media/noman/E0948A169489EF7A/evolutionary-hpo/` | GitHub: `Noman-Nom/evolutionary-hpo-cifar10` |
| **Shared Python venv** | `/media/noman/E0948A169489EF7A/evolutionary-hpo/venv/bin/python` | Used for *both* this repo and the BBO work below — BBO has no venv of its own |
| **BBO publication repo — ACTIVE, edit here** | `/media/noman/E0948A169489EF7A/my-hpp-publication-work/BBO` | Fresh clone of the professor's repo. GitHub: `DmitryEfremenko/BBO`. All Task 1–3 work and the DE bounds fix happened here. |
| BBO-main/, BBO-prof/ — **stale, do not edit** | `/media/noman/E0948A169489EF7A/evolutionary-hpo/BBO-main/`, `.../BBO-prof/` | Superseded by the fresh clone above; kept around only as historical reference. If a task mentions "BBO-main", redirect to the path above. |
| Thesis LaTeX source | `/home/noman/noman-thesis-final/` | See "Thesis LaTeX" section below |
| Defense slides / speaking notes | `/media/noman/E0948A169489EF7A/evolutionary-hpo/my-ppt/` | |
| Publication scope docs | `/media/noman/E0948A169489EF7A/evolutionary-hpo/publication_scope.md` (+ `.pdf`) | Section 9's "hybrid is required" framing is **stale** — see reframing note below |
| Task hand-off summaries | `my-hpp-publication-work/BBO/TASK1_SUMMARY.md`, `TASK2_SUMMARY.md`, `TASK3_SUMMARY.md`, `MEETING_SUMMARY.md` | Read these first when resuming after a break |
| Downloaded research papers | `/media/noman/E0948A169489EF7A/evolutionary-hpo/papers_mcp/` | |
| Antiplagiat certificate/report | `/media/noman/E0948A169489EF7A/evolutionary-hpo/` (the two PDFs in this dir) | |

---

## Project Structure

```
evolutionary-hpo/
├── data/
│   └── loaders.py               # GPU-resident CIFAR-10 loader (critical — read below)
├── models/
│   └── cnn.py                   # ModernCNN — configurable conv blocks
├── optimizers/
│   ├── base_optimizer.py        # Abstract base with log/linear scaling
│   ├── genetic_algorithm.py     # GA with LHS init, tournament selection, adaptive mutation
│   ├── differential_evolution.py # DE optimizer (added after thesis GA work)
│   └── random_search.py         # Simple baseline
├── utils/
│   ├── trainer.py               # AMP training, GPU-accumulation, early stopping
│   └── seed_utils.py            # Reproducibility
├── experiments/
│   ├── config.yaml              # All hyperparameters and settings
│   ├── run_experiment.py        # Main entry point
│   └── recover_phase2.py        # Resume a crashed Phase 2 without re-running Phase 1
├── runner(1)/                   # Professor's reference framework code (read-only reference)
├── results/                     # Created at runtime, gitignored
└── papers_mcp/                  # Downloaded research papers
```

---

## Environment Setup (Ubuntu/Linux)

```bash
git clone https://github.com/Noman-Nom/evolutionary-hpo-cifar10.git
cd evolutionary-hpo-cifar10

# Install NVIDIA driver + CUDA 12.x first (see below), then:
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Verify GPU is available
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

### NVIDIA Driver + CUDA on Ubuntu (one-time setup)

```bash
# Add NVIDIA repo and install driver
sudo apt update
sudo ubuntu-drivers autoinstall
sudo reboot

# After reboot — install CUDA toolkit
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install cuda-toolkit-12-4
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
source ~/.bashrc
```

---

## Running Experiments (one seed at a time — required)

**Runtime: ~6–8 hours per seed** on Quadro T2000 (4GB). Never run all seeds in one session — reboot between seeds to clear GPU state, otherwise you risk `CUDA error: unspecified launch failure` (thermal/driver issue, not a code bug).

```bash
source venv/bin/activate

# GA — Seed 42
python experiments/run_experiment.py --optimizer genetic_algorithm --seeds 42

# DE — Seed 42
python experiments/run_experiment.py --optimizer differential_evolution --seeds 42

# RS — Seed 42
python experiments/run_experiment.py --optimizer random_search --seeds 42
```

Run seeds 42, 123, 999 one at a time for each optimizer.

Results are saved to `results/EvoHPO_CIFAR10_<timestamp>/`.

---

## Phase 2 Recovery (if Phase 2 crashes mid-run)

Phase 1 is saved in `phase1_history.json`. Do NOT re-run the whole experiment. Use:

```bash
python experiments/recover_phase2.py \
  --run_dir results/EvoHPO_CIFAR10_<TIMESTAMP> \
  --optimizer <genetic_algorithm|differential_evolution|random_search> \
  --seed <N>
```

It reads the saved best config, retrains Phase 2 only, and writes `best_model.pth`, `training_history.json`, `best_config.json`, and updates `summary.json`.

---

## Architecture — Key Design Decisions

### Two-Phase Training
- **Phase 1 (proxy)**: 10 epochs max, patience=3, fixed LR (no scheduler). Used by optimizers to rank configs.
- **Phase 2 (full)**: 60 epochs max, patience=12, CosineAnnealingLR. Only the best config found is retrained.

### GPU-Resident Data Loading (`data/loaders.py`)
All 50,000 CIFAR-10 images are loaded into GPU VRAM once at session start (~739 MB).
Each batch is a pure GPU tensor slice — zero CPU-GPU transfer per batch.
**Critical on Windows WDDM**: any `.item()` call inside the training loop forces CPU-GPU sync and kills performance.

### Zero-Sync Training (`utils/trainer.py`)
The trainer accumulates loss and correct-predictions as GPU tensors, only calling `.item()` **twice per epoch** (at the end), not per batch.
This reduces GPU syncs from ~950/epoch → 4/epoch.

### GPU Augmentation (`data/loaders.py → _augment_batch`)
- Horizontal flip: `torch.where` on GPU — no sync
- Random crop: offsets generated on **CPU** (`int(torch.randint(...))`) — no GPU sync
- Total sync points during augmentation: **0**

### Genetic Algorithm (`optimizers/genetic_algorithm.py`)
Novel contributions for thesis:
- **Latin Hypercube Sampling (LHS)** for initial population — guarantees uniform coverage of search space
- **Adaptive mutation sigma** — shrinks on stagnation, grows on improvement
- **Population diversity tracking** — mean pairwise Euclidean distance in gene space
- **Arithmetic + uniform crossover** — BLX-alpha blend
- **Elitism (k=2)** — top-2 configs always survive unchanged
- Tournament selection with `exclude` parameter to prevent self-pairing

GA budget: 30 evaluations total = 10 initial population (Gen 0) + 2 generations × 10 offspring

---

## Search Space

| Hyperparameter      | Min      | Max    | Scale  |
|---------------------|----------|--------|--------|
| learning_rate       | 0.0001   | 0.01   | log    |
| batch_size          | 128      | 512    | log    |
| conv_channels_base  | 32       | 128    | log    |
| num_conv_blocks     | 2        | 4      | linear |
| fc_hidden           | 128      | 512    | linear |
| dropout             | 0.1      | 0.5    | linear |
| weight_decay        | 0.00001  | 0.001  | log    |

---

## Hardware Context

- GPU: NVIDIA Quadro T2000 with Max-Q Design (4GB VRAM)
- On **Windows**: runs in WDDM mode — high CPU-GPU sync overhead (was 300-600s/epoch before fixes)
- On **Ubuntu/Linux**: runs without WDDM — expected 3-5× faster (~60-100s/epoch target)

---

## Results Location

After each run, results are in:
```
results/EvoHPO_CIFAR10_<timestamp>/
├── config.yaml                          # Exact config used
├── summary.json                         # Final test accuracies per seed
├── genetic_algorithm/
│   └── seed_<N>/
│       ├── phase1_history.json          # All trial configs + val_acc
│       ├── generation_stats.json        # Per-generation: best/mean/worst/diversity/sigma
│       ├── best_config.json             # Best hyperparameters found
│       ├── best_model.pth               # Saved model weights
│       └── training_history.json        # Phase 2 train/val curves
```

---

## Common Issues

**CUDA not available after Ubuntu install:**
```bash
nvidia-smi          # check driver loaded
nvcc --version      # check CUDA toolkit
python -c "import torch; print(torch.version.cuda)"
```

**CIFAR-10 not downloaded yet:**
Run any experiment — it auto-downloads to `./data/cifar10/` on first run.

**Out of GPU memory:**
Reduce `conv_channels_base` max to 64 or `batch_size` max to 256 in `experiments/config.yaml`.

**Experiment running silently for too long:**
Normal — Phase 1 prints trial results, not per-epoch output. Each trial prints one line when done.
If nothing prints for >20 min on Linux, check GPU utilization: `watch -n1 nvidia-smi`

**CUDA launch failure mid-run:**
Thermal/driver issue — not a code bug. Reboot machine, then use `recover_phase2.py` to resume Phase 2 only.

---

## Thesis LaTeX (separate directory)

The thesis document lives at `/home/noman/noman-thesis-final/`.
Compile from that directory:

```bash
cd /home/noman/noman-thesis-final
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

### Key settings in `settings.tex`
- `\usepackage[T2A,T1]{fontenc}` — T2A first so Cyrillic is default encoding
- `\usepackage[english,russian]{babel}` — Russian is main language (last in list)
- `\addto\captionsrussian{...}` — overrides Figure/Table/Contents names to English
- `\usepackage{cmap}` + `\input{glyphtounicode}` + `\pdfgentounicode=1` — fixes Antiplagiat "masking/insertion" false positive from mixed Cyrillic/Latin fonts

### Encoding rule for Cyrillic files
Any `.tex` file that contains Cyrillic text must start with:
```latex
\selectlanguage{russian}
```
And end with:
```latex
\selectlanguage{english}
```
Files affected: `preliminary/title_page.tex`, `preliminary/zadanie.tex`, appendices with Cyrillic.

### Antiplagiat
- Certificate and report are in `/media/noman/E0948A169489EF7A/evolutionary-hpo/`
- The "masking/insertion" flags on pages 36, 38, 40, 43 are a LaTeX false positive from mixed font encodings — fixed by the `cmap`/`glyphtounicode`/`pdfgentounicode=1` additions in `settings.tex`
- After recompiling with the fix, re-submit to Antiplagiat to confirm flags are gone

---

## Publication Planning (post-thesis)

The supervisor wants to build a **public, community-extensible optimizer-benchmark framework** and publish it.

**Target journal:** Swarm and Evolutionary Computation (Elsevier, SWEVO, Q1) — IF ≈ 10

**Working repo:** `/media/noman/E0948A169489EF7A/my-hpp-publication-work/BBO` — a fresh clone of `DmitryEfremenko/BBO`. This supersedes both `BBO-main/` and `BBO-prof/` under this repo, which are stale and should not be edited (see Important Paths above).

**Status as of 2026-09-09: Tasks 1–3 are functionally complete**, a full corrected 3-dimension benchmark run has been executed and verified, and formal statistical results are in the README. What remains is mostly write-up (the paper itself) plus the still-unstarted adaptive hybrid (secondary contribution, optional).

### Contribution Framing (reframed in the meeting)

The earlier `publication_scope.pdf` framed an *adaptive DE-PSO hybrid* as the primary novelty. The professor **reframed** it: the headline contribution is the **comprehensive collection + fair comparison itself**, released as a **public reference project** others can extend. Other papers propose one new method; the strong point here is collecting ALL existing methods under one base class and comparing them fairly under a fixed budget. A novel hybrid is still welcome but is no longer the selling point. (Section 9 of `publication_scope.md`, which still calls the hybrid "required," is the one part of that doc that predates this reframing — do not treat it as binding.)

### Two Algorithm Families

1. **Evolutionary / DE** — DE, JADE, L-SHADE, SaDE, DE-SVD (+ an exponential-crossover variant of each), CMA-ES, GA — 12 methods
2. **Swarm / animal-behavior** — PSO, GWO, Bat, Cuckoo, ACO, Firefly, Fish School, Dispersive Flies, Gravitational — 9 methods
3. Other nature-inspired — Harmony Search, Immune — 2 methods
4. Local/direct/hybrid/baseline — Nelder-Mead, GA-PSO Hybrid, **Random Search (baseline)** — 3 methods

**26 methods total**, all auto-discovered by `benchmark.py` via AST inspection of `methods/*.py` — see `BBO/README.md` for the full catalog table.

### BBO Structure (current, in the working repo above)

- **Base class:** `methods/optimizer.py` — `Optimizer(task)` where `task` = dict(name, func, bounds, budget). Abstract `minimize()`; `run_multiple_times(n_runs)` → `best_mean`/`best_std`. Fixed budget → `iterations = budget // pop_size`.
- **Task pool:** `problems/tasks.py` — `OptimizationTaskPool`, 10 functions (Sphere, Quadratic, Rosenbrock, Zakharov, Rastrigin, Schwefel, Styblinski-Tang, Ackley, Griewank, Levy), each dependency-free and validated against a closed-form optimum. `problems/transformations.py` adds rotate/shift/noise for CEC-style difficulty.
- **Driver:** `benchmark.py` — the primary driver (CLI + Python API, method auto-discovery, `EvaluationLimiter` enforcing the fixed budget). `run_benchmarks.py` is a simpler Excel-output driver kept for backward compatibility.
- **Statistics/figures:** `analysis/significance_tests.py` (Friedman + paired Wilcoxon signed-rank, Holm-corrected), `analysis/plots.py` (box plots + convergence curves, PDF+PNG, Okabe-Ito colorblind-safe palette), `analysis/generate_convergence_data.py` (per-evaluation history → compact JSON).
- **Tests:** `tests/` — 56 tests, `python -m unittest discover -s tests`.
- Legacy/draft files at the repo root (`DE_parallel.py`, `DE_PSO.py`, `prior_DE.py`, `multi_objective.py`, `multi_objective_draft.py`, `neuro.py`, `sobol_analysis.py`, `to_be_implemented.py`, `benchmark_analysis.ipynb`) are **not part of the active 26-method pipeline** — pre-existing scaffolding from the professor's original repo. Leave alone unless a task explicitly calls for them.

### The 4 Tasks (from the meeting) — status

1. **Task 1 — Clean the methods.** ✅ Done. Every method inherits `Optimizer`, imports work standalone, all methods wired into `benchmark.py`'s auto-discovery (23 → 26 after fixing a transitive-closure bug in the AST walk). See `TASK1_SUMMARY.md`.
2. **Task 2 — Extend the problem pool.** ✅ Done. 4 → 10 problems; benchmark now runs at 10D / 30D / 50D. See `TASK2_SUMMARY.md`.
3. **Task 3 — DE crossover variants.** ✅ Done. Exponential-crossover siblings added for DE, JADE, L-SHADE, SaDE, DE-SVD (5 new classes), isolating crossover type as its own comparison dimension. See `TASK3_SUMMARY.md`.
4. **Later (Step 2) — Multi-objective / Pareto front.** Not started. Drafts exist: `multi_objective.py`, `multi_objective_draft.py`.

**Beyond the 4 tasks — a full corrected benchmark run has since been completed:**
- 26 methods × 10 problems × 31 runs × {10D, 30D, 50D} = **24,180 runs, 0 failures**.
- A real correctness bug was found and fixed during this run: `DE` and `DEExponentialCrossover` did not clip mutant vectors into the search box, so on functions like Schwefel the population could drift arbitrarily far outside `[-500, 500]` and report an invalid "best" value as if it were a legitimate result (225/930 and 264/930 runs affected pre-fix, worst overshoot ~7.9M). Fixed in both files; `tests/test_bounds_respected.py` now guards the invariant for every auto-discovered method. **This changes real conclusions** — DE no longer "wins" Schwefel, and once corrected, plain DE is not statistically distinguishable from Random Search, while its exponential-crossover sibling is (30W/0L).
- The original `analysis/significance_tests.py` also had a real statistical bug (unpaired Wilcoxon rank-sum on a paired design, no multiple-comparison correction) — rewritten to use paired Wilcoxon signed-rank + Holm-Bonferroni. This moved the "significantly better than Random Search" count from 5/25 to 15/25 methods.
- Current headline result: **Nelder-Mead and Grey Wolf Optimizer lead the table** (avg. Friedman rank ≈3.1–3.2 of 26) at a 1000-evaluation budget — a 1965 local-search method outperforming 24 metaheuristics is an honest and citable finding for a fair-comparison paper. Full numbers, the win/loss table, and all 6 figures (box plots + convergence curves × 3 dimensions) are in `BBO/README.md` under "Preliminary Results."

### Workflow

Noman works on a **branch** → pushes → professor reviews → merges to `main`. Repo intended to go **public** so others contribute methods. Current local branches in the working repo: `main`, `methods-cleanup`, `task2-extend-problem-pool`, `task3-de-crossover-variants`. As of the last check, the DE bounds fix + regression test + new `analysis/` scripts + regenerated figures + README update are sitting uncommitted on `main` — confirm with `git status`/`git log` before assuming what has actually reached `origin`.

### Evaluation Protocol (Asymmetric — cost-matched)

- **Synthetic math functions:** 31 independent runs, fixed budget of 1000 evaluations (flat, not scaled by dimension — matches the professor's "max one minute per optimization"). Friedman test (overall) + paired Wilcoxon signed-rank vs. Random Search baseline with Holm-Bonferroni correction. Primary quantitative evidence.
- **CIFAR-10 CNN task:** 3–5 seeds only (6–8 hr/seed). Real-world demonstration. Not yet run inside the BBO framework itself — thesis code (this repo) is the current source for those results.
- **Metrics:** best objective value, average Friedman rank, win/loss count vs. baseline, convergence speed (median best-so-far + IQR band), stability (std across runs).

### Interface Resolution (thesis → framework)

The thesis maximizes accuracy; the framework minimizes. **Solution:** an adapter (seed: `neuro.py`, currently one of the not-yet-integrated legacy files) decodes a search vector into hyperparameters, runs Phase 1 proxy training, returns **negated** validation accuracy. Minimizing negated accuracy = maximizing accuracy. No change to thesis code. Not yet wired up — remains a to-do if the paper wants a CIFAR-10 result produced through the BBO framework itself rather than through this repo's own experiment runner.

### Scope docs

`publication_scope.pdf` / `publication_scope.md` (8 sections) capture the framework design. Note: the "adaptive hybrid = primary novelty" framing in those docs predates the meeting reframing above — see Contribution Framing.
