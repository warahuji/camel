"""Robustness Testing - Monte Carlo simulation and Walk-Forward Analysis.

Provides tools to validate that generated strategies are not curve-fitted
and have genuine predictive power.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.genome import Strategy
from .backtester import BacktestConfig, BacktestResult, Backtester


# =============================================================================
# Monte Carlo Simulation
# =============================================================================

@dataclass
class MonteCarloConfig:
    """Configuration for Monte Carlo simulation."""
    num_simulations: int = 100
    # Methods to apply
    randomize_trade_order: bool = True
    skip_trades_pct: float = 0.1         # Skip 10% of trades randomly
    randomize_spread: bool = True
    spread_variation_pct: float = 0.5    # +/- 50% spread variation
    randomize_slippage: bool = True
    slippage_pips: float = 1.0
    randomize_params: bool = False
    param_variation_pct: float = 0.1     # +/- 10% parameter variation
    confidence_level: float = 0.95


@dataclass
class MonteCarloResult:
    """Results of Monte Carlo simulation."""
    original_result: BacktestResult | None = None
    simulated_net_profits: list[float] = field(default_factory=list)
    simulated_max_drawdowns: list[float] = field(default_factory=list)
    simulated_sharpe_ratios: list[float] = field(default_factory=list)

    # Confidence intervals
    net_profit_ci: tuple[float, float] = (0.0, 0.0)
    max_drawdown_ci: tuple[float, float] = (0.0, 0.0)
    sharpe_ci: tuple[float, float] = (0.0, 0.0)
    probability_of_profit: float = 0.0

    def compute_confidence_intervals(self, confidence: float = 0.95) -> None:
        """Compute confidence intervals from simulation results."""
        alpha = (1 - confidence) / 2

        if self.simulated_net_profits:
            profits = sorted(self.simulated_net_profits)
            n = len(profits)
            lo = int(alpha * n)
            hi = int((1 - alpha) * n)
            self.net_profit_ci = (profits[lo], profits[min(hi, n - 1)])
            self.probability_of_profit = sum(1 for p in profits if p > 0) / n

        if self.simulated_max_drawdowns:
            dds = sorted(self.simulated_max_drawdowns)
            n = len(dds)
            lo = int(alpha * n)
            hi = int((1 - alpha) * n)
            self.max_drawdown_ci = (dds[lo], dds[min(hi, n - 1)])

        if self.simulated_sharpe_ratios:
            sharpes = sorted(self.simulated_sharpe_ratios)
            n = len(sharpes)
            lo = int(alpha * n)
            hi = int((1 - alpha) * n)
            self.sharpe_ci = (sharpes[lo], sharpes[min(hi, n - 1)])

    def passed(self, min_profit_probability: float = 0.8) -> bool:
        """Check if the strategy passes Monte Carlo validation."""
        return self.probability_of_profit >= min_profit_probability


def run_monte_carlo(
    original_result: BacktestResult,
    config: MonteCarloConfig | None = None,
) -> MonteCarloResult:
    """Run Monte Carlo simulation on backtest results.

    This shuffles trade sequences, skips trades, and adds noise
    to assess the robustness of the strategy.
    """
    config = config or MonteCarloConfig()
    mc_result = MonteCarloResult(original_result=original_result)

    if not original_result.trades:
        return mc_result

    original_pnls = [t.pnl for t in original_result.trades]

    for _ in range(config.num_simulations):
        pnls = list(original_pnls)

        # Randomize trade order
        if config.randomize_trade_order:
            random.shuffle(pnls)

        # Skip trades randomly
        if config.skip_trades_pct > 0:
            pnls = [p for p in pnls if random.random() > config.skip_trades_pct]

        # Add slippage noise
        if config.randomize_slippage:
            pnls = [p + random.gauss(0, config.slippage_pips) for p in pnls]

        if not pnls:
            continue

        pnl_arr = np.array(pnls)
        equity = np.cumsum(np.concatenate([[original_result.initial_capital], pnl_arr]))
        peak = np.maximum.accumulate(equity)
        drawdown = peak - equity
        max_dd = float(np.max(drawdown))
        net_profit = float(np.sum(pnl_arr))

        sharpe = 0.0
        if len(pnl_arr) > 1 and np.std(pnl_arr) > 0:
            sharpe = float(np.mean(pnl_arr) / np.std(pnl_arr) * np.sqrt(252))

        mc_result.simulated_net_profits.append(net_profit)
        mc_result.simulated_max_drawdowns.append(max_dd)
        mc_result.simulated_sharpe_ratios.append(sharpe)

    mc_result.compute_confidence_intervals(config.confidence_level)
    return mc_result


# =============================================================================
# Walk-Forward Analysis
# =============================================================================

@dataclass
class WalkForwardConfig:
    """Configuration for Walk-Forward Analysis."""
    num_windows: int = 5
    in_sample_ratio: float = 0.7  # 70% IS, 30% OOS
    anchored: bool = False        # If True, IS always starts from beginning


@dataclass
class WFWindow:
    """A single walk-forward window result."""
    window_idx: int
    is_start: int
    is_end: int
    oos_start: int
    oos_end: int
    is_result: BacktestResult | None = None
    oos_result: BacktestResult | None = None
    is_fitness: float = 0.0
    oos_fitness: float = 0.0
    efficiency: float = 0.0  # OOS/IS ratio


@dataclass
class WalkForwardResult:
    """Results of Walk-Forward Analysis."""
    windows: list[WFWindow] = field(default_factory=list)
    overall_oos_net_profit: float = 0.0
    overall_efficiency: float = 0.0
    passed: bool = False

    def compute_summary(self, min_efficiency: float = 0.5) -> None:
        """Compute overall WFA results."""
        if not self.windows:
            return

        self.overall_oos_net_profit = sum(
            w.oos_result.net_profit for w in self.windows if w.oos_result
        )

        efficiencies = [w.efficiency for w in self.windows if w.is_fitness != 0]
        self.overall_efficiency = np.mean(efficiencies) if efficiencies else 0.0
        self.passed = self.overall_efficiency >= min_efficiency


def run_walk_forward(
    strategy: Strategy,
    data: dict[str, np.ndarray],
    backtester: Backtester,
    config: WalkForwardConfig | None = None,
    timestamps: np.ndarray | None = None,
) -> WalkForwardResult:
    """Run Walk-Forward Analysis.

    Splits data into rolling IS/OOS windows and tests strategy on each.
    """
    config = config or WalkForwardConfig()
    n = len(data["close"])
    result = WalkForwardResult()

    window_size = n // config.num_windows
    if window_size < 50:
        return result

    for i in range(config.num_windows):
        total_start = 0 if config.anchored else i * window_size
        total_end = (i + 1) * window_size
        if i == config.num_windows - 1:
            total_end = n

        is_len = int((total_end - total_start) * config.in_sample_ratio)
        is_start = total_start
        is_end = total_start + is_len
        oos_start = is_end
        oos_end = total_end

        if oos_end - oos_start < 20:
            continue

        # Slice data
        is_data = {k: v[is_start:is_end] for k, v in data.items()}
        oos_data = {k: v[oos_start:oos_end] for k, v in data.items()}
        is_ts = timestamps[is_start:is_end] if timestamps is not None else None
        oos_ts = timestamps[oos_start:oos_end] if timestamps is not None else None

        # Backtest on IS and OOS
        is_result = backtester.run(strategy, is_data, is_ts)
        oos_result = backtester.run(strategy, oos_data, oos_ts)

        # Efficiency
        efficiency = 0.0
        if is_result.net_profit != 0:
            efficiency = oos_result.net_profit / abs(is_result.net_profit)

        window = WFWindow(
            window_idx=i,
            is_start=is_start, is_end=is_end,
            oos_start=oos_start, oos_end=oos_end,
            is_result=is_result, oos_result=oos_result,
            is_fitness=is_result.net_profit,
            oos_fitness=oos_result.net_profit,
            efficiency=efficiency,
        )
        result.windows.append(window)

    result.compute_summary()
    return result


# =============================================================================
# Combined Robustness Test
# =============================================================================

@dataclass
class RobustnessResult:
    """Combined robustness test results."""
    monte_carlo: MonteCarloResult | None = None
    walk_forward: WalkForwardResult | None = None
    passed: bool = False

    def evaluate(self, mc_profit_prob: float = 0.8, wf_efficiency: float = 0.5) -> bool:
        mc_ok = self.monte_carlo.passed(mc_profit_prob) if self.monte_carlo else True
        wf_ok = self.walk_forward.passed if self.walk_forward else True
        self.passed = mc_ok and wf_ok
        return self.passed


def run_robustness_tests(
    strategy: Strategy,
    backtest_result: BacktestResult,
    data: dict[str, np.ndarray],
    backtester: Backtester,
    mc_config: MonteCarloConfig | None = None,
    wf_config: WalkForwardConfig | None = None,
    timestamps: np.ndarray | None = None,
) -> RobustnessResult:
    """Run all robustness tests on a strategy."""
    result = RobustnessResult()

    result.monte_carlo = run_monte_carlo(backtest_result, mc_config)
    result.walk_forward = run_walk_forward(strategy, data, backtester, wf_config, timestamps)
    result.evaluate()

    return result
