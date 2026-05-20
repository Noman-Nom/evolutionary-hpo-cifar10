"""
Genetic Algorithm for Hyperparameter Optimisation
==================================================

Novel contributions vs standard GA:
  1. Latin Hypercube Sampling (LHS) initialisation  — guarantees uniform
     coverage of the 7-dimensional search space from generation 0,
     avoiding the clustering that pure random initialisation produces
     with small populations (N=10).
  2. Adaptive dual crossover  — alternates uniform crossover (preserves
     schema building blocks) with arithmetic crossover (exploits
     continuous gene similarity) based on generation parity.
  3. Self-adaptive mutation sigma  — sigma shrinks on stagnation and
     recovers on improvement, balancing exploration and exploitation
     automatically throughout the search.
  4. Population diversity tracking  — mean pairwise Euclidean distance
     in gene space is logged every generation, enabling post-hoc
     analysis of premature convergence.
  5. Elitism with fitness inheritance  — top-k individuals skip
     re-evaluation, saving compute budget for new offspring.
"""

import math
import random
from typing import Callable, Dict, List, Optional, Tuple

from .base_optimizer import BaseOptimizer


class Individual:
    """One candidate solution — genes stored in normalised [0, 1] unit space."""

    def __init__(self, vector: List[float]):
        self.vector: List[float] = vector
        self.fitness: Optional[float] = None

    def clone(self) -> "Individual":
        ind = Individual(self.vector.copy())
        ind.fitness = self.fitness
        return ind

    def distance(self, other: "Individual") -> float:
        """Euclidean distance in gene space."""
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(self.vector, other.vector)))


# ---------------------------------------------------------------------------
# Latin Hypercube Sampling
# ---------------------------------------------------------------------------

def latin_hypercube_sample(n_samples: int, n_dims: int) -> List[List[float]]:
    """
    Generate `n_samples` points in [0,1]^n_dims using Latin Hypercube Sampling.

    Each dimension is divided into n_samples equal intervals. One sample is
    placed randomly within each interval, then the intervals are shuffled
    independently per dimension. This guarantees uniform marginal coverage —
    critical when population size is small relative to search space dimensionality.
    """
    samples = []
    for _ in range(n_samples):
        samples.append([0.0] * n_dims)

    for d in range(n_dims):
        # One sample per interval [k/n, (k+1)/n]
        intervals = list(range(n_samples))
        random.shuffle(intervals)
        for i, interval in enumerate(intervals):
            lo = interval / n_samples
            hi = (interval + 1) / n_samples
            samples[i][d] = lo + random.random() * (hi - lo)

    return samples


# ---------------------------------------------------------------------------
# Genetic Algorithm
# ---------------------------------------------------------------------------

class GeneticAlgorithmOptimizer(BaseOptimizer):
    """
    Genetic Algorithm HPO with LHS initialisation and adaptive operators.

    Parameters
    ----------
    search_space      : dict  — hyperparameter bounds (same format as framework)
    population_size   : int   — individuals per generation
    crossover_prob    : float — probability of crossover between two parents
    mutation_prob     : float — per-gene mutation probability
    mutation_sigma    : float — initial Gaussian mutation std-dev (unit space)
    mutation_sigma_min: float — floor for adaptive sigma
    tournament_size   : int   — tournament selection pool size
    elitism_k         : int   — elite individuals copied unchanged each generation
    adaptive_mutation : bool  — enable self-adaptive sigma
    adaptive_every    : int   — generations between sigma adaptation checks
    seed              : int
    """

    def __init__(
        self,
        search_space: Dict,
        population_size: int   = 10,
        crossover_prob: float  = 0.9,
        mutation_prob: float   = 0.2,
        mutation_sigma: float  = 0.15,
        mutation_sigma_min: float = 0.02,
        tournament_size: int   = 3,
        elitism_k: int         = 2,
        adaptive_mutation: bool = True,
        adaptive_every: int    = 2,
        seed: int              = 42,
    ):
        super().__init__(search_space, seed)

        self.population_size    = population_size
        self.crossover_prob     = crossover_prob
        self.mutation_prob      = mutation_prob
        self.mutation_sigma     = mutation_sigma
        self.mutation_sigma_min = mutation_sigma_min
        self.tournament_size    = tournament_size
        self.elitism_k          = min(elitism_k, population_size - 2)
        self.adaptive_mutation  = adaptive_mutation
        self.adaptive_every     = adaptive_every

        self.n_genes = len(search_space)
        self._sigma  = mutation_sigma

        # Per-generation statistics saved for thesis visualisation
        self.generation_stats: List[Dict] = []

    # ------------------------------------------------------------------
    # Initialisation — Latin Hypercube Sampling
    # ------------------------------------------------------------------
    def _init_population(self) -> List[Individual]:
        lhs_vectors = latin_hypercube_sample(self.population_size, self.n_genes)
        return [Individual(vec) for vec in lhs_vectors]

    # ------------------------------------------------------------------
    # Population diversity metric
    # ------------------------------------------------------------------
    def _mean_diversity(self, population: List[Individual]) -> float:
        """Mean pairwise Euclidean distance between all individuals."""
        n = len(population)
        if n < 2:
            return 0.0
        total = 0.0
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                total += population[i].distance(population[j])
                count += 1
        return total / count

    # ------------------------------------------------------------------
    # Selection — Tournament (prevents self-pairing)
    # ------------------------------------------------------------------
    def _tournament_select(self, population: List[Individual],
                           exclude: Optional[Individual] = None) -> Individual:
        pool = [ind for ind in population if ind is not exclude]
        if not pool:
            pool = population
        candidates = random.sample(pool, min(self.tournament_size, len(pool)))
        return max(candidates, key=lambda x: x.fitness)

    # ------------------------------------------------------------------
    # Crossover — Uniform
    # ------------------------------------------------------------------
    def _uniform_crossover(self, pa: Individual, pb: Individual
                           ) -> Tuple[Individual, Individual]:
        if random.random() > self.crossover_prob:
            return pa.clone(), pb.clone()

        ca, cb = [], []
        for g in range(self.n_genes):
            if random.random() < 0.5:
                ca.append(pa.vector[g]); cb.append(pb.vector[g])
            else:
                ca.append(pb.vector[g]); cb.append(pa.vector[g])
        return Individual(ca), Individual(cb)

    # ------------------------------------------------------------------
    # Crossover — Arithmetic (BLX-alpha blend)
    # ------------------------------------------------------------------
    def _arithmetic_crossover(self, pa: Individual, pb: Individual
                               ) -> Tuple[Individual, Individual]:
        if random.random() > self.crossover_prob:
            return pa.clone(), pb.clone()

        alpha = random.uniform(0.3, 0.7)
        ca = [max(0.0, min(1.0, alpha * a + (1 - alpha) * b))
              for a, b in zip(pa.vector, pb.vector)]
        cb = [max(0.0, min(1.0, (1 - alpha) * a + alpha * b))
              for a, b in zip(pa.vector, pb.vector)]
        return Individual(ca), Individual(cb)

    # ------------------------------------------------------------------
    # Mutation — Gaussian with boundary repair
    # ------------------------------------------------------------------
    def _mutate(self, individual: Individual) -> Individual:
        vec = individual.vector.copy()
        for i in range(self.n_genes):
            if random.random() < self.mutation_prob:
                vec[i] += random.gauss(0.0, self._sigma)
                vec[i] = max(0.0, min(1.0, vec[i]))
        return Individual(vec)

    # ------------------------------------------------------------------
    # Self-adaptive sigma
    # ------------------------------------------------------------------
    def _adapt_sigma(self, generation: int) -> None:
        if not self.adaptive_mutation:
            return
        if generation < self.adaptive_every:
            return
        if generation % self.adaptive_every != 0:
            return

        # Look at last `adaptive_every` generation bests
        window = [s["best"] for s in self.generation_stats[-self.adaptive_every:]]
        improvement = max(window) - min(window)

        if improvement < 1e-4:
            # Stagnation — shrink sigma to intensify local search
            self._sigma = max(self._sigma * 0.6, self.mutation_sigma_min)
            print(f"    [GA] Stagnation — sigma → {self._sigma:.4f}")
        else:
            # Progress — allow sigma to recover toward initial value
            self._sigma = min(self._sigma * 1.2, self.mutation_sigma)

    # ------------------------------------------------------------------
    # Main optimisation loop
    # ------------------------------------------------------------------
    def optimize(self, objective: Callable, n_evaluations: int) -> Tuple[Dict, float]:
        print(f"\n{'='*55}")
        print(f"[Genetic Algorithm]  Budget={n_evaluations} | "
              f"pop={self.population_size} | elites={self.elitism_k} | "
              f"cx={self.crossover_prob} | mut_prob={self.mutation_prob} | "
              f"sigma={self.mutation_sigma} | init=LHS")
        print(f"{'='*55}")

        population   = self._init_population()
        eval_counter = [0]

        # ── Generation 0: evaluate initial LHS population ──────────────
        print(f"\n  [Gen 0] Evaluating initial population (LHS)...")
        for ind in population:
            if eval_counter[0] >= n_evaluations:
                break
            config      = self.vector_to_config(ind.vector)
            score       = objective(config, trial_number=eval_counter[0])
            ind.fitness = score
            self.record(config, score)
            eval_counter[0] += 1

        population = [ind for ind in population if ind.fitness is not None]
        population.sort(key=lambda x: x.fitness, reverse=True)

        diversity = self._mean_diversity(population)
        self.generation_stats.append({
            "generation": 0,
            "best":  population[0].fitness,
            "mean":  sum(i.fitness for i in population) / len(population),
            "worst": population[-1].fitness,
            "diversity": diversity,
            "sigma": self._sigma,
            "evals": eval_counter[0],
        })
        print(f"  Gen  0 | best={population[0].fitness:.4f} | "
              f"mean={self.generation_stats[-1]['mean']:.4f} | "
              f"diversity={diversity:.4f} | evals={eval_counter[0]}")

        generation = 0
        while eval_counter[0] < n_evaluations:
            generation += 1
            self._adapt_sigma(generation)

            # ── Elitism ─────────────────────────────────────────────────
            new_pop = [ind.clone() for ind in population[:self.elitism_k]]

            # ── Generate offspring ───────────────────────────────────────
            while len(new_pop) < self.population_size:
                pa = self._tournament_select(population)
                pb = self._tournament_select(population, exclude=pa)

                # Alternate crossover operators each generation
                if generation % 2 == 0:
                    ca, cb = self._uniform_crossover(pa, pb)
                else:
                    ca, cb = self._arithmetic_crossover(pa, pb)

                ca = self._mutate(ca)
                cb = self._mutate(cb)

                new_pop.append(ca)
                if len(new_pop) < self.population_size:
                    new_pop.append(cb)

            # ── Evaluate new (unevaluated) individuals ───────────────────
            for ind in new_pop:
                if ind.fitness is not None:
                    continue                          # elite — skip
                if eval_counter[0] >= n_evaluations:
                    break
                config      = self.vector_to_config(ind.vector)
                score       = objective(config, trial_number=eval_counter[0])
                ind.fitness = score
                self.record(config, score)
                eval_counter[0] += 1

            # ── Survivor selection: keep best population_size ────────────
            evaluated = [ind for ind in new_pop if ind.fitness is not None]
            evaluated.sort(key=lambda x: x.fitness, reverse=True)
            population = evaluated[:self.population_size]

            # ── Log generation statistics ────────────────────────────────
            diversity = self._mean_diversity(population)
            gen_best  = population[0].fitness
            gen_mean  = sum(i.fitness for i in population) / len(population)
            gen_worst = population[-1].fitness

            self.generation_stats.append({
                "generation": generation,
                "best":       gen_best,
                "mean":       gen_mean,
                "worst":      gen_worst,
                "diversity":  diversity,
                "sigma":      self._sigma,
                "evals":      eval_counter[0],
            })
            print(f"  Gen {generation:2d} | best={gen_best:.4f} | "
                  f"mean={gen_mean:.4f} | worst={gen_worst:.4f} | "
                  f"diversity={diversity:.4f} | sigma={self._sigma:.4f} | "
                  f"evals={eval_counter[0]}/{n_evaluations}")

        print(f"\n[GA] Finished. Best val accuracy: {self.best_score:.4f}")
        print(f"     Best config: {self.best_config}")
        return self.best_config, self.best_score
