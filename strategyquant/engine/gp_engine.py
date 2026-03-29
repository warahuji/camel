"""Genetic Programming Engine - Evolves trading strategies using GP.

Implements selection, crossover, mutation, and island model
for evolving populations of trading strategies.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..core.building_blocks import (
    random_comparison_node,
    random_condition_tree,
    random_value_node,
)
from ..core.genome import (
    ComparisonOp,
    LogicalOp,
    Node,
    NodeType,
    Strategy,
    get_random_subtree,
    swap_subtree,
)
from ..core.strategy_builder import StrategyBuilderConfig, build_random_strategy
from .backtester import BacktestResult, Backtester


@dataclass
class GPConfig:
    """Configuration for the GP engine."""
    population_size: int = 100
    generations: int = 50
    tournament_size: int = 5
    crossover_rate: float = 0.7
    mutation_rate: float = 0.2
    reproduction_rate: float = 0.1
    elitism_count: int = 2
    max_tree_depth: int = 4
    max_strategy_complexity: int = 50
    num_islands: int = 1
    migration_interval: int = 5
    migration_count: int = 2
    allowed_indicators: list[str] | None = None
    builder_config: StrategyBuilderConfig = field(default_factory=StrategyBuilderConfig)


@dataclass
class Individual:
    """A strategy with its fitness score."""
    strategy: Strategy
    fitness: float = 0.0
    backtest_result: BacktestResult | None = None
    generation: int = 0


FitnessFunc = Callable[[BacktestResult], float]


def default_fitness(result: BacktestResult) -> float:
    """Default fitness function: Return/DD ratio with trade count penalty."""
    if result.total_trades < 30:
        return -1000.0
    if result.net_profit <= 0:
        return result.net_profit / 1000.0
    score = result.return_dd_ratio * 0.4 + result.sharpe_ratio * 0.3 + result.profit_factor * 0.2
    # Bonus for consistency
    if result.win_rate > 0.4:
        score += result.win_rate * 0.1
    return score


class GPEngine:
    """Genetic Programming engine for evolving trading strategies."""

    def __init__(self, config: GPConfig | None = None):
        self.config = config or GPConfig()
        self._best_ever: Individual | None = None
        self._generation_stats: list[dict[str, Any]] = []

    def run(
        self,
        backtester: Backtester,
        data: dict[str, np.ndarray],
        fitness_func: FitnessFunc | None = None,
        timestamps: np.ndarray | None = None,
        callback: Callable[[int, list[Individual]], None] | None = None,
    ) -> list[Individual]:
        """Run the GP evolution.

        Args:
            backtester: Backtester instance for fitness evaluation
            data: OHLCV data dict
            fitness_func: Custom fitness function (default: return/dd + sharpe)
            timestamps: Optional timestamp array
            callback: Called after each generation with (gen_num, population)

        Returns:
            Final population sorted by fitness (best first)
        """
        fitness_func = fitness_func or default_fitness

        if self.config.num_islands > 1:
            return self._run_islands(backtester, data, fitness_func, timestamps, callback)

        population = self._initialize_population()
        self._evaluate_population(population, backtester, data, fitness_func, timestamps)

        for gen in range(self.config.generations):
            population = self._evolve_generation(population, gen)
            self._evaluate_population(population, backtester, data, fitness_func, timestamps)
            population.sort(key=lambda ind: ind.fitness, reverse=True)

            # Track best
            if self._best_ever is None or population[0].fitness > self._best_ever.fitness:
                self._best_ever = Individual(
                    strategy=population[0].strategy.copy(),
                    fitness=population[0].fitness,
                    backtest_result=population[0].backtest_result,
                    generation=gen,
                )

            # Stats
            fitnesses = [ind.fitness for ind in population]
            self._generation_stats.append({
                "generation": gen,
                "best_fitness": max(fitnesses),
                "avg_fitness": np.mean(fitnesses),
                "worst_fitness": min(fitnesses),
                "best_trades": population[0].backtest_result.total_trades if population[0].backtest_result else 0,
            })

            if callback:
                callback(gen, population)

        population.sort(key=lambda ind: ind.fitness, reverse=True)
        return population

    def _run_islands(
        self,
        backtester: Backtester,
        data: dict[str, np.ndarray],
        fitness_func: FitnessFunc,
        timestamps: np.ndarray | None,
        callback: Callable | None,
    ) -> list[Individual]:
        """Run GP with island model."""
        island_size = self.config.population_size // self.config.num_islands
        islands: list[list[Individual]] = []

        for _ in range(self.config.num_islands):
            island = self._initialize_population(island_size)
            self._evaluate_population(island, backtester, data, fitness_func, timestamps)
            islands.append(island)

        for gen in range(self.config.generations):
            for i, island in enumerate(islands):
                islands[i] = self._evolve_generation(island, gen)
                self._evaluate_population(islands[i], backtester, data, fitness_func, timestamps)
                islands[i].sort(key=lambda ind: ind.fitness, reverse=True)

            # Migration
            if gen > 0 and gen % self.config.migration_interval == 0:
                self._migrate(islands)

            # Track best across all islands
            all_individuals = [ind for island in islands for ind in island]
            best = max(all_individuals, key=lambda ind: ind.fitness)
            if self._best_ever is None or best.fitness > self._best_ever.fitness:
                self._best_ever = Individual(
                    strategy=best.strategy.copy(),
                    fitness=best.fitness,
                    backtest_result=best.backtest_result,
                    generation=gen,
                )

            if callback:
                callback(gen, all_individuals)

        all_individuals = [ind for island in islands for ind in island]
        all_individuals.sort(key=lambda ind: ind.fitness, reverse=True)
        return all_individuals

    def _migrate(self, islands: list[list[Individual]]) -> None:
        """Migrate top individuals between islands (ring topology)."""
        n = len(islands)
        migrants = []
        for island in islands:
            top = [copy.deepcopy(ind) for ind in island[:self.config.migration_count]]
            migrants.append(top)

        for i in range(n):
            target = (i + 1) % n
            for migrant in migrants[i]:
                # Replace worst individuals
                islands[target][-1] = migrant
                islands[target].sort(key=lambda ind: ind.fitness, reverse=True)

    def _initialize_population(self, size: int | None = None) -> list[Individual]:
        """Create initial random population."""
        pop_size = size or self.config.population_size
        population = []
        for i in range(pop_size):
            strategy = build_random_strategy(
                config=self.config.builder_config,
                name=f"Gen0_Ind{i}",
            )
            population.append(Individual(strategy=strategy))
        return population

    def _evaluate_population(
        self,
        population: list[Individual],
        backtester: Backtester,
        data: dict[str, np.ndarray],
        fitness_func: FitnessFunc,
        timestamps: np.ndarray | None,
    ) -> None:
        """Evaluate fitness for all unevaluated individuals."""
        for ind in population:
            if ind.backtest_result is None:
                try:
                    result = backtester.run(ind.strategy, data, timestamps)
                    ind.backtest_result = result
                    ind.fitness = fitness_func(result)
                except Exception:
                    ind.fitness = -10000.0
                    ind.backtest_result = BacktestResult()

    def _evolve_generation(self, population: list[Individual], gen: int) -> list[Individual]:
        """Create next generation from current population."""
        population.sort(key=lambda ind: ind.fitness, reverse=True)
        new_pop: list[Individual] = []

        # Elitism
        for i in range(min(self.config.elitism_count, len(population))):
            elite = Individual(
                strategy=population[i].strategy.copy(),
                fitness=population[i].fitness,
                backtest_result=population[i].backtest_result,
                generation=gen + 1,
            )
            new_pop.append(elite)

        # Fill rest
        while len(new_pop) < len(population):
            r = random.random()
            if r < self.config.crossover_rate:
                p1 = self._tournament_select(population)
                p2 = self._tournament_select(population)
                child = self._crossover(p1.strategy, p2.strategy)
            elif r < self.config.crossover_rate + self.config.mutation_rate:
                parent = self._tournament_select(population)
                child = self._mutate(parent.strategy)
            else:
                parent = self._tournament_select(population)
                child = parent.strategy.copy()

            # Enforce complexity limit
            if child.complexity() <= self.config.max_strategy_complexity:
                child.name = f"Gen{gen + 1}_Ind{len(new_pop)}"
                new_pop.append(Individual(strategy=child, generation=gen + 1))

        return new_pop

    def _tournament_select(self, population: list[Individual]) -> Individual:
        """Tournament selection."""
        contestants = random.sample(population, min(self.config.tournament_size, len(population)))
        return max(contestants, key=lambda ind: ind.fitness)

    def _crossover(self, parent1: Strategy, parent2: Strategy) -> Strategy:
        """Crossover: swap subtrees between two parent strategies."""
        child = parent1.copy()

        if child.entry_long and parent2.entry_long:
            node1, p1, idx1 = get_random_subtree(child.entry_long)
            node2, _, _ = get_random_subtree(parent2.entry_long)
            donor = node2.copy()
            child.entry_long = swap_subtree(child.entry_long, node1, p1, idx1, donor)

        if child.entry_short and parent2.entry_short:
            node1, p1, idx1 = get_random_subtree(child.entry_short)
            node2, _, _ = get_random_subtree(parent2.entry_short)
            donor = node2.copy()
            child.entry_short = swap_subtree(child.entry_short, node1, p1, idx1, donor)

        return child

    def _mutate(self, parent: Strategy) -> Strategy:
        """Mutation: randomly modify a node in the strategy."""
        child = parent.copy()

        target_tree = random.choice(
            [t for t in [child.entry_long, child.entry_short] if t is not None]
        ) if any([child.entry_long, child.entry_short]) else None

        if target_tree is None:
            return child

        node, parent_node, child_idx = get_random_subtree(target_tree)
        mutation_type = random.choice(["replace_subtree", "change_operator", "change_params"])

        if mutation_type == "replace_subtree":
            new_node = random_condition_tree(
                max_depth=2,
                allowed_indicators=self.config.allowed_indicators,
            )
            if target_tree is child.entry_long:
                child.entry_long = swap_subtree(target_tree, node, parent_node, child_idx, new_node)
            else:
                child.entry_short = swap_subtree(target_tree, node, parent_node, child_idx, new_node)

        elif mutation_type == "change_operator":
            if node.node_type == NodeType.LOGICAL:
                node.value = random.choice(list(LogicalOp))
            elif node.node_type == NodeType.COMPARISON:
                node.value = random.choice(list(ComparisonOp))

        elif mutation_type == "change_params":
            if node.node_type == NodeType.INDICATOR:
                from ..core.building_blocks import INDICATORS
                if node.value in INDICATORS:
                    spec = INDICATORS[node.value]
                    for param_spec in spec.params:
                        if random.random() < 0.5:
                            node.params[param_spec.name] = param_spec.random_value()
            elif node.node_type == NodeType.CONSTANT:
                node.value = round(node.value + random.gauss(0, node.value * 0.1 + 1), 2)

        return child

    @property
    def best_strategy(self) -> Individual | None:
        return self._best_ever

    @property
    def generation_stats(self) -> list[dict[str, Any]]:
        return self._generation_stats
