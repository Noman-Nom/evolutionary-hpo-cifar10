from typing import Callable, Dict, Tuple
from .base_optimizer import BaseOptimizer


class RandomSearchOptimizer(BaseOptimizer):
    """Pure random sampling baseline."""

    def optimize(self, objective: Callable, n_evaluations: int) -> Tuple[Dict, float]:
        print(f"\n[Random Search] Budget: {n_evaluations} evaluations")
        for i in range(n_evaluations):
            config = self.sample_config()
            score  = objective(config, trial_number=i)
            self.record(config, score)
            print(f"  Trial {i+1:3d}/{n_evaluations} | acc={score:.4f} | best={self.best_score:.4f}")

        return self.best_config, self.best_score
