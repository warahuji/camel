"""Workflow Engine - Orchestrates the full strategy generation pipeline.

Pipeline: Generate → Backtest → Filter → Robustness Test → Export
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..core.genome import Strategy
from ..core.strategy_builder import StrategyBuilderConfig, build_random_strategy
from .backtester import BacktestConfig, BacktestResult, Backtester
from .gp_engine import GPConfig, GPEngine, Individual, default_fitness
from .robustness import (
    MonteCarloConfig,
    RobustnessResult,
    WalkForwardConfig,
    run_robustness_tests,
)


@dataclass
class FilterCriteria:
    """Criteria for filtering strategies."""
    min_trades: int = 30
    min_profit_factor: float = 1.2
    max_drawdown_pct: float = 0.3
    min_sharpe: float = 0.5
    min_win_rate: float = 0.35
    max_consecutive_losses: int = 15
    min_net_profit: float = 0.0

    def passes(self, result: BacktestResult) -> bool:
        return (
            result.total_trades >= self.min_trades
            and result.profit_factor >= self.min_profit_factor
            and result.max_drawdown_pct <= self.max_drawdown_pct
            and result.sharpe_ratio >= self.min_sharpe
            and result.win_rate >= self.min_win_rate
            and result.max_consecutive_losses <= self.max_consecutive_losses
            and result.net_profit >= self.min_net_profit
        )


@dataclass
class WorkflowConfig:
    """Configuration for the full workflow."""
    mode: str = "genetic"  # "genetic" or "random"
    # Random mode
    num_random_strategies: int = 10000
    # GP mode
    gp_config: GPConfig = field(default_factory=GPConfig)
    # Common
    builder_config: StrategyBuilderConfig = field(default_factory=StrategyBuilderConfig)
    backtest_config: BacktestConfig = field(default_factory=BacktestConfig)
    filter_criteria: FilterCriteria = field(default_factory=FilterCriteria)
    # Robustness
    run_robustness: bool = True
    mc_config: MonteCarloConfig = field(default_factory=MonteCarloConfig)
    wf_config: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    # Output
    max_results: int = 10
    output_dir: str = "output"


@dataclass
class StrategyResult:
    """A strategy with its complete evaluation results."""
    strategy: Strategy
    backtest: BacktestResult
    robustness: RobustnessResult | None = None
    rank: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = {
            "name": self.strategy.name,
            "rank": self.rank,
            "pseudocode": self.strategy.to_pseudocode(),
            "backtest": self.backtest.to_dict(),
        }
        if self.robustness and self.robustness.monte_carlo:
            mc = self.robustness.monte_carlo
            d["monte_carlo"] = {
                "probability_of_profit": mc.probability_of_profit,
                "net_profit_ci": list(mc.net_profit_ci),
                "max_drawdown_ci": list(mc.max_drawdown_ci),
                "passed": mc.passed(),
            }
        if self.robustness and self.robustness.walk_forward:
            wf = self.robustness.walk_forward
            d["walk_forward"] = {
                "overall_efficiency": wf.overall_efficiency,
                "oos_net_profit": wf.overall_oos_net_profit,
                "passed": wf.passed,
            }
        return d


class Workflow:
    """Orchestrates the full strategy generation pipeline."""

    def __init__(self, config: WorkflowConfig | None = None):
        self.config = config or WorkflowConfig()
        self.results: list[StrategyResult] = []
        self._log: list[str] = []

    def run(
        self,
        data: dict[str, np.ndarray],
        timestamps: np.ndarray | None = None,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> list[StrategyResult]:
        """Run the complete workflow.

        Args:
            data: OHLCV data dict
            timestamps: Optional timestamp array
            progress_callback: Called with (message, progress_pct)
        """
        self._log_msg("Starting workflow", progress_callback, 0.0)
        backtester = Backtester(self.config.backtest_config)

        if self.config.mode == "genetic":
            candidates = self._run_genetic(backtester, data, timestamps, progress_callback)
        else:
            candidates = self._run_random(backtester, data, timestamps, progress_callback)

        # Filter
        self._log_msg(f"Filtering {len(candidates)} candidates", progress_callback, 0.6)
        filtered = [
            c for c in candidates
            if c.backtest_result and self.config.filter_criteria.passes(c.backtest_result)
        ]
        self._log_msg(f"{len(filtered)} strategies passed filters", progress_callback, 0.65)

        # Sort by fitness
        filtered.sort(key=lambda c: c.fitness, reverse=True)
        top = filtered[:self.config.max_results]

        # Robustness testing
        self.results = []
        for i, ind in enumerate(top):
            sr = StrategyResult(
                strategy=ind.strategy,
                backtest=ind.backtest_result,
                rank=i + 1,
            )
            if self.config.run_robustness and ind.backtest_result:
                self._log_msg(
                    f"Robustness testing strategy {i + 1}/{len(top)}",
                    progress_callback, 0.7 + 0.25 * (i / max(len(top), 1)),
                )
                sr.robustness = run_robustness_tests(
                    ind.strategy, ind.backtest_result, data, backtester,
                    self.config.mc_config, self.config.wf_config, timestamps,
                )
            self.results.append(sr)

        # Final sort: robustness-passed first, then by backtest quality
        self.results.sort(
            key=lambda r: (
                r.robustness.passed if r.robustness else False,
                r.backtest.sharpe_ratio,
            ),
            reverse=True,
        )
        for i, r in enumerate(self.results):
            r.rank = i + 1

        self._log_msg(f"Workflow complete: {len(self.results)} strategies", progress_callback, 1.0)
        return self.results

    def _run_genetic(
        self, backtester: Backtester, data: dict[str, np.ndarray],
        timestamps: np.ndarray | None,
        progress_callback: Callable | None,
    ) -> list[Individual]:
        self._log_msg("Running genetic evolution", progress_callback, 0.05)
        self.config.gp_config.builder_config = self.config.builder_config

        engine = GPEngine(self.config.gp_config)
        total_gens = self.config.gp_config.generations

        def gp_callback(gen: int, pop: list[Individual]) -> None:
            pct = 0.05 + 0.55 * (gen / total_gens)
            best = max(pop, key=lambda x: x.fitness)
            self._log_msg(
                f"Gen {gen}/{total_gens} | Best fitness: {best.fitness:.4f} | "
                f"Trades: {best.backtest_result.total_trades if best.backtest_result else 0}",
                progress_callback, pct,
            )

        population = engine.run(backtester, data, timestamps=timestamps, callback=gp_callback)
        return population

    def _run_random(
        self, backtester: Backtester, data: dict[str, np.ndarray],
        timestamps: np.ndarray | None,
        progress_callback: Callable | None,
    ) -> list[Individual]:
        self._log_msg("Running random generation", progress_callback, 0.05)
        candidates: list[Individual] = []
        total = self.config.num_random_strategies

        for i in range(total):
            strategy = build_random_strategy(self.config.builder_config, f"Random_{i}")
            try:
                result = backtester.run(strategy, data, timestamps)
                fitness = default_fitness(result)
                candidates.append(Individual(
                    strategy=strategy, fitness=fitness, backtest_result=result,
                ))
            except Exception:
                continue

            if i % 100 == 0:
                pct = 0.05 + 0.55 * (i / total)
                self._log_msg(f"Generated {i}/{total} strategies", progress_callback, pct)

        return candidates

    def save_results(self, output_dir: str | None = None) -> Path:
        """Save results to JSON."""
        out = Path(output_dir or self.config.output_dir)
        out.mkdir(parents=True, exist_ok=True)

        results_data = [r.to_dict() for r in self.results]
        filepath = out / f"results_{int(time.time())}.json"
        with open(filepath, "w") as f:
            json.dump(results_data, f, indent=2, default=str)

        return filepath

    def _log_msg(self, msg: str, callback: Callable | None, pct: float) -> None:
        self._log.append(msg)
        if callback:
            callback(msg, pct)
