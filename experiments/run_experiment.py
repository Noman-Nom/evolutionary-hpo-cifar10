"""
Main experiment runner.
Usage:
    python experiments/run_experiment.py --optimizer genetic_algorithm --seeds 42
"""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loaders import get_cifar10_loaders, preload_cifar10
from models.cnn import create_cnn_from_config
from optimizers.genetic_algorithm import GeneticAlgorithmOptimizer
from optimizers.random_search import RandomSearchOptimizer
from utils.seed_utils import set_seed
from utils.trainer import ModelTrainer


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path: str) -> Dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Objective function  (Phase 1 — proxy evaluation)
# ---------------------------------------------------------------------------

def make_objective(cfg: Dict, device: torch.device, base_seed: int,
                   cifar_data: tuple, n_evaluations: int = 30):
    """
    Returns a closure that trains a config for Phase 1 proxy epochs.
    cifar_data: (X_train, Y_train, X_test, Y_test) pre-loaded tensors.
    """
    tc = cfg["training"]
    X_train, Y_train, X_test, Y_test = cifar_data
    _count = [0]

    def objective(config: Dict, trial_number: int = 0) -> float:
        _count[0] += 1
        set_seed(base_seed + trial_number)

        print(f"  [Trial {_count[0]:2d}/{n_evaluations}] "
              f"blocks={int(config['num_conv_blocks'])} "
              f"ch={int(config['conv_channels_base'])} "
              f"lr={config['learning_rate']:.5f} "
              f"bs={int(config['batch_size'])} "
              f"fc={int(config['fc_hidden'])} "
              f"drop={config['dropout']:.2f}",
              flush=True)

        train_loader, val_loader, _ = get_cifar10_loaders(
            batch_size=int(config["batch_size"]),
            X_train=X_train, Y_train=Y_train,
            X_test=X_test,   Y_test=Y_test,
        )

        model = create_cnn_from_config(config)
        optim = torch.optim.Adam(
            model.parameters(),
            lr=float(config["learning_rate"]),
            weight_decay=float(config["weight_decay"]),
        )

        trainer = ModelTrainer(model, device, optim, scheduler=None, verbose=False)
        _, best_val = trainer.fit(
            train_loader, val_loader,
            max_epochs=tc["phase1_max_epochs"],
            patience=tc["phase1_patience"],
            print_every=tc["phase1_max_epochs"] + 1,  # silent in Phase 1
        )
        print(f"    => val_acc={best_val:.4f}", flush=True)
        return best_val

    return objective


# ---------------------------------------------------------------------------
# Phase 2 — full retraining of best config
# ---------------------------------------------------------------------------

def retrain_best(config: Dict, cfg: Dict, device: torch.device,
                 base_seed: int, run_dir: Path,
                 cifar_data: tuple) -> Tuple[float, Dict]:
    tc           = cfg["training"]
    retrain_seed = base_seed + 10000
    set_seed(retrain_seed)

    X_train, Y_train, X_test, Y_test = cifar_data
    train_loader, val_loader, test_loader = get_cifar10_loaders(
        batch_size=int(config["batch_size"]),
        X_train=X_train, Y_train=Y_train,
        X_test=X_test,   Y_test=Y_test,
    )

    model = create_cnn_from_config(config)
    optim = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=tc["phase2_max_epochs"], eta_min=1e-6)

    trainer = ModelTrainer(model, device, optim, sched, verbose=False)
    history, best_val = trainer.fit(
        train_loader, val_loader,
        max_epochs=tc["phase2_max_epochs"],
        patience=tc["phase2_patience"],
        print_every=10,
    )
    test_acc = trainer.evaluate(test_loader)

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "best_model.pth")
    with open(run_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(run_dir / "best_config.json", "w") as f:
        json.dump({**config, "phase1_best_val": best_val,
                   "phase2_test_acc": test_acc}, f, indent=2)

    print(f"\n  Phase 2 test accuracy  : {test_acc:.4f}")
    print(f"  Phase 2 best val acc   : {best_val:.4f}")
    return test_acc, history


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(config_path: str = "experiments/config.yaml", cfg_override: Dict = None):
    cfg    = cfg_override if cfg_override is not None else load_config(config_path)
    ec     = cfg["experiment"]
    device = torch.device(ec["device"] if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"  Experiment : {ec['name']}")
    print(f"  Device     : {device}")
    print(f"  Seeds      : {ec['seeds']}")
    print(f"  Budget     : {ec['n_evaluations']} evaluations per optimizer")
    print(f"{'='*60}\n")

    # ── Load CIFAR-10 ONCE for the entire session ────────────────────────
    data_dir   = cfg.get("data_dir", "./data/cifar10")
    cifar_data = preload_cifar10(data_dir)

    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(ec["output_dir"]) / f"{ec['name']}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f)

    search_space  = cfg["search_space"]
    n_evaluations = ec["n_evaluations"]
    summary       = {}

    for seed in ec["seeds"]:
        print(f"\n{'='*60}")
        print(f"  SEED {seed}")
        print(f"{'='*60}")
        set_seed(seed)
        summary[seed] = {}
        objective = make_objective(cfg, device, base_seed=seed,
                                   cifar_data=cifar_data,
                                   n_evaluations=n_evaluations)

        for opt_name in ["random_search", "genetic_algorithm"]:
            if not cfg["optimizers"].get(opt_name, {}).get("enabled", False):
                continue

            print(f"\n--- {opt_name.upper()} | seed={seed} ---")
            oc     = cfg["optimizers"][opt_name]
            kwargs = dict(search_space=search_space, seed=seed)

            if opt_name == "genetic_algorithm":
                kwargs.update(
                    population_size    = oc["population_size"],
                    crossover_prob     = oc["crossover_prob"],
                    mutation_prob      = oc["mutation_prob"],
                    mutation_sigma     = oc["mutation_sigma"],
                    mutation_sigma_min = oc.get("mutation_sigma_min", 0.02),
                    tournament_size    = oc["tournament_size"],
                    elitism_k          = oc["elitism_k"],
                    adaptive_mutation  = oc["adaptive_mutation"],
                    adaptive_every     = oc["adaptive_every"],
                )
                optimizer = GeneticAlgorithmOptimizer(**kwargs)
            else:
                optimizer = RandomSearchOptimizer(**kwargs)

            best_config, best_val = optimizer.optimize(objective, n_evaluations)

            run_dir = output_dir / opt_name / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)

            with open(run_dir / "phase1_history.json", "w") as f:
                json.dump(optimizer.history, f, indent=2)

            if hasattr(optimizer, "generation_stats"):
                with open(run_dir / "generation_stats.json", "w") as f:
                    json.dump(optimizer.generation_stats, f, indent=2)

            print(f"\n[Phase 2] Retraining best config — {opt_name} seed={seed}")
            print(f"  Config: {best_config}")
            test_acc, _ = retrain_best(best_config, cfg, device, seed,
                                       run_dir, cifar_data)

            summary[seed][opt_name] = {
                "phase1_best_val": round(best_val, 6),
                "phase2_test_acc": round(test_acc, 6),
                "best_config":     best_config,
            }

    # ── Summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  FINAL SUMMARY")
    print(f"{'='*60}")
    import statistics as st
    for opt_name in ["random_search", "genetic_algorithm"]:
        accs = [summary[s][opt_name]["phase2_test_acc"]
                for s in ec["seeds"] if opt_name in summary.get(s, {})]
        if not accs:
            continue
        mean = st.mean(accs)
        std  = st.stdev(accs) if len(accs) > 1 else 0.0
        print(f"  {opt_name:25s} | mean={mean:.4f}  std={std:.4f}  "
              f"max={max(accs):.4f}  min={min(accs):.4f}")

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Results saved → {output_dir}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evolutionary HPO for CIFAR-10")
    parser.add_argument("--config",    default="experiments/config.yaml")
    parser.add_argument("--optimizer", choices=["random_search", "genetic_algorithm"],
                        help="Run only this optimizer")
    parser.add_argument("--seeds",     nargs="+", type=int,
                        help="Seeds to run, e.g. --seeds 42")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.optimizer:
        for name in cfg["optimizers"]:
            cfg["optimizers"][name]["enabled"] = (name == args.optimizer)
        print(f"[CLI] Optimizer: {args.optimizer}")

    if args.seeds:
        cfg["experiment"]["seeds"] = args.seeds
        print(f"[CLI] Seeds: {args.seeds}")

    run(args.config, cfg_override=cfg)
