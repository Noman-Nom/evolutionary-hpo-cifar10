import math
import random
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Tuple


class BaseOptimizer(ABC):
    """Abstract base for all HPO algorithms."""

    def __init__(self, search_space: Dict[str, Dict], seed: int = 42):
        self.search_space = search_space
        self.seed = seed
        random.seed(seed)

        self.history: List[Dict] = []
        self.best_score: float = -float("inf")
        self.best_config: Dict = {}

    # ------------------------------------------------------------------
    # Sampling helpers
    # ------------------------------------------------------------------
    def _sample_param(self, name: str) -> Any:
        spec = self.search_space[name]
        lo, hi, scale = spec["min"], spec["max"], spec.get("scale", "linear")
        ptype = spec["type"]

        u = random.random()
        if scale == "log":
            value = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
        else:
            value = lo + u * (hi - lo)

        return int(round(value)) if ptype == "int" else float(value)

    def sample_config(self) -> Dict:
        return {name: self._sample_param(name) for name in self.search_space}

    # ------------------------------------------------------------------
    # Normalisation helpers (used by population-based optimizers)
    # ------------------------------------------------------------------
    def _to_unit(self, name: str, value: float) -> float:
        spec = self.search_space[name]
        lo, hi = spec["min"], spec["max"]
        if spec.get("scale") == "log":
            return (math.log(value) - math.log(lo)) / (math.log(hi) - math.log(lo))
        return (value - lo) / (hi - lo)

    def _from_unit(self, name: str, u: float) -> Any:
        u = max(0.0, min(1.0, u))
        spec = self.search_space[name]
        lo, hi = spec["min"], spec["max"]
        if spec.get("scale") == "log":
            value = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
        else:
            value = lo + u * (hi - lo)
        return int(round(value)) if spec["type"] == "int" else float(value)

    def config_to_vector(self, config: Dict) -> List[float]:
        return [self._to_unit(n, config[n]) for n in self.search_space]

    def vector_to_config(self, vec: List[float]) -> Dict:
        return {n: self._from_unit(n, vec[i]) for i, n in enumerate(self.search_space)}

    # ------------------------------------------------------------------
    # Record keeping
    # ------------------------------------------------------------------
    def record(self, config: Dict, score: float):
        self.history.append({"config": config, "score": score})
        if score > self.best_score:
            self.best_score = score
            self.best_config = config.copy()

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------
    @abstractmethod
    def optimize(self, objective: Callable, n_evaluations: int) -> Tuple[Dict, float]:
        """Run the search. Returns (best_config, best_score)."""
