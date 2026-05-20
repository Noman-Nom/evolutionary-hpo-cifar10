# Evolutionary HPO for CIFAR-10 — Project Guide

## What This Project Is

Thesis project: **"Hyperparameter Optimization of Neural Networks using Evolutionary Algorithms"**

Implements a Genetic Algorithm (GA) to search hyperparameters of a CNN trained on CIFAR-10.
Compared against Random Search (RS) as a baseline.
The user also has PSO and Bayesian Optimization results from a separate older project.

## Project Structure

```
evolutionary-hpo/
├── data/
│   └── loaders.py          # GPU-resident CIFAR-10 loader (critical — read below)
├── models/
│   └── cnn.py              # ModernCNN — configurable conv blocks
├── optimizers/
│   ├── base_optimizer.py   # Abstract base with log/linear scaling
│   ├── genetic_algorithm.py # GA with LHS init, tournament selection, adaptive mutation
│   └── random_search.py    # Simple baseline
├── utils/
│   ├── trainer.py          # AMP training, GPU-accumulation, early stopping
│   └── seed_utils.py       # Reproducibility
├── experiments/
│   ├── config.yaml         # All hyperparameters and settings
│   └── run_experiment.py   # Main entry point
└── results/                # Created at runtime, gitignored
```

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

## Running the GA (one seed at a time — recommended)

```bash
cd evolutionary-hpo-cifar10
source venv/bin/activate

# Seed 42
python experiments/run_experiment.py --optimizer genetic_algorithm --seeds 42

# Seed 123 (after seed 42 finishes)
python experiments/run_experiment.py --optimizer genetic_algorithm --seeds 123

# Seed 999 (after seed 123 finishes)
python experiments/run_experiment.py --optimizer genetic_algorithm --seeds 999
```

Results are saved to `results/EvoHPO_CIFAR10_<timestamp>/`.

## Architecture — Key Design Decisions

### Two-Phase Training
- **Phase 1 (proxy)**: 15 epochs max, patience=5, fixed LR (no scheduler). Used by GA to rank configs.
- **Phase 2 (full)**: 150 epochs max, patience=25, CosineAnnealingLR. Only the best config found by GA is retrained.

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

## Hardware Context

- GPU: NVIDIA Quadro T2000 with Max-Q Design (4GB VRAM)
- On **Windows**: runs in WDDM mode — high CPU-GPU sync overhead (was 300-600s/epoch before fixes)
- On **Ubuntu/Linux**: runs without WDDM — expected 3-5× faster (target: ~60-100s/epoch)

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
