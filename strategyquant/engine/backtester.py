"""Backtesting Engine - Fast vectorized backtester for trading strategies.

Evaluates strategy expression trees against historical OHLCV data
and computes performance metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.building_blocks import compute_indicator
from ..core.genome import (
    ComparisonOp,
    LogicalOp,
    Node,
    NodeType,
    PriceField,
    Strategy,
    TimeValue,
)


@dataclass
class Trade:
    """A single completed trade."""
    entry_bar: int
    exit_bar: int
    side: str  # "long" or "short"
    entry_price: float
    exit_price: float
    pnl: float
    pnl_pips: float
    bars_held: int


@dataclass
class BacktestResult:
    """Results of a backtest."""
    trades: list[Trade] = field(default_factory=list)
    equity_curve: np.ndarray = field(default_factory=lambda: np.array([]))
    initial_capital: float = 10000.0

    # Performance metrics
    net_profit: float = 0.0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    avg_trade_pnl: float = 0.0
    max_consecutive_losses: int = 0
    return_dd_ratio: float = 0.0

    def compute_metrics(self) -> None:
        """Compute all performance metrics from trades."""
        if not self.trades:
            return

        self.total_trades = len(self.trades)
        pnls = np.array([t.pnl for t in self.trades])

        self.net_profit = float(np.sum(pnls))
        self.gross_profit = float(np.sum(pnls[pnls > 0])) if np.any(pnls > 0) else 0.0
        self.gross_loss = float(np.sum(pnls[pnls < 0])) if np.any(pnls < 0) else 0.0
        self.winning_trades = int(np.sum(pnls > 0))
        self.losing_trades = int(np.sum(pnls < 0))
        self.win_rate = self.winning_trades / self.total_trades if self.total_trades > 0 else 0.0
        self.profit_factor = (self.gross_profit / abs(self.gross_loss)) if self.gross_loss != 0 else float("inf")
        self.avg_trade_pnl = self.net_profit / self.total_trades if self.total_trades > 0 else 0.0

        # Equity curve
        self.equity_curve = np.cumsum(np.concatenate([[self.initial_capital], pnls]))

        # Max drawdown
        peak = np.maximum.accumulate(self.equity_curve)
        drawdown = (peak - self.equity_curve)
        self.max_drawdown = float(np.max(drawdown)) if len(drawdown) > 0 else 0.0
        dd_pct = drawdown / peak
        self.max_drawdown_pct = float(np.max(dd_pct)) if len(dd_pct) > 0 else 0.0

        # Sharpe ratio (annualized, assuming daily)
        if len(pnls) > 1 and np.std(pnls) > 0:
            self.sharpe_ratio = float(np.mean(pnls) / np.std(pnls) * np.sqrt(252))
        else:
            self.sharpe_ratio = 0.0

        # Sortino ratio
        downside = pnls[pnls < 0]
        if len(downside) > 1 and np.std(downside) > 0:
            self.sortino_ratio = float(np.mean(pnls) / np.std(downside) * np.sqrt(252))
        else:
            self.sortino_ratio = 0.0

        # Return/DD ratio
        if self.max_drawdown > 0:
            self.return_dd_ratio = self.net_profit / self.max_drawdown
        else:
            self.return_dd_ratio = float("inf") if self.net_profit > 0 else 0.0

        # Max consecutive losses
        max_consec = 0
        current_consec = 0
        for pnl in pnls:
            if pnl < 0:
                current_consec += 1
                max_consec = max(max_consec, current_consec)
            else:
                current_consec = 0
        self.max_consecutive_losses = max_consec

    def to_dict(self) -> dict[str, Any]:
        return {
            "net_profit": self.net_profit,
            "total_trades": self.total_trades,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "max_drawdown": self.max_drawdown,
            "max_drawdown_pct": self.max_drawdown_pct,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "return_dd_ratio": self.return_dd_ratio,
            "avg_trade_pnl": self.avg_trade_pnl,
            "max_consecutive_losses": self.max_consecutive_losses,
        }


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""
    initial_capital: float = 10000.0
    spread_pips: float = 1.0
    commission_per_trade: float = 0.0
    pip_value: float = 0.0001  # For forex (e.g., EURUSD)
    position_size: float = 1.0  # Lots
    lot_size: float = 100000.0


class Backtester:
    """Fast backtesting engine."""

    def __init__(self, config: BacktestConfig | None = None):
        self.config = config or BacktestConfig()
        self._indicator_cache: dict[str, np.ndarray] = {}

    def run(self, strategy: Strategy, data: dict[str, np.ndarray],
            timestamps: np.ndarray | None = None) -> BacktestResult:
        """Run a backtest of a strategy on OHLCV data.

        Args:
            strategy: The strategy to test
            data: Dict with keys 'open', 'high', 'low', 'close', 'volume'
            timestamps: Optional array of timestamps for time-based conditions
        """
        self._indicator_cache.clear()
        open_ = data["open"]
        high = data["high"]
        low = data["low"]
        close = data["close"]
        volume = data["volume"]
        n = len(close)

        # Evaluate entry signals
        long_signals = self._evaluate_tree(strategy.entry_long, data, timestamps) if strategy.entry_long else np.zeros(n, dtype=bool)
        short_signals = self._evaluate_tree(strategy.entry_short, data, timestamps) if strategy.entry_short else np.zeros(n, dtype=bool)

        # Simulate trades bar by bar
        trades: list[Trade] = []
        position = 0  # 0=flat, 1=long, -1=short
        entry_bar = 0
        entry_price = 0.0

        for i in range(1, n):
            if position == 0:
                # Check for entry
                if long_signals[i - 1]:
                    position = 1
                    entry_bar = i
                    entry_price = open_[i] + self.config.spread_pips * self.config.pip_value
                elif short_signals[i - 1]:
                    position = -1
                    entry_bar = i
                    entry_price = open_[i] - self.config.spread_pips * self.config.pip_value

            elif position == 1:
                # Check long exit
                exit_price = self._check_exit(
                    strategy.exit_long, position, entry_price, entry_bar, i,
                    data, timestamps, high[i], low[i], close[i], open_[i],
                )
                if exit_price is not None:
                    pnl_pips = (exit_price - entry_price) / self.config.pip_value
                    pnl = pnl_pips * self.config.pip_value * self.config.position_size * self.config.lot_size - self.config.commission_per_trade
                    trades.append(Trade(
                        entry_bar=entry_bar, exit_bar=i, side="long",
                        entry_price=entry_price, exit_price=exit_price,
                        pnl=pnl, pnl_pips=pnl_pips, bars_held=i - entry_bar,
                    ))
                    position = 0

            elif position == -1:
                # Check short exit
                exit_price = self._check_exit(
                    strategy.exit_short, position, entry_price, entry_bar, i,
                    data, timestamps, high[i], low[i], close[i], open_[i],
                )
                if exit_price is not None:
                    pnl_pips = (entry_price - exit_price) / self.config.pip_value
                    pnl = pnl_pips * self.config.pip_value * self.config.position_size * self.config.lot_size - self.config.commission_per_trade
                    trades.append(Trade(
                        entry_bar=entry_bar, exit_bar=i, side="short",
                        entry_price=entry_price, exit_price=exit_price,
                        pnl=pnl, pnl_pips=pnl_pips, bars_held=i - entry_bar,
                    ))
                    position = 0

        result = BacktestResult(trades=trades, initial_capital=self.config.initial_capital)
        result.compute_metrics()
        return result

    def _check_exit(self, exit_rule, position: int, entry_price: float,
                    entry_bar: int, current_bar: int, data: dict[str, np.ndarray],
                    timestamps: np.ndarray | None,
                    bar_high: float, bar_low: float, bar_close: float,
                    bar_open: float) -> float | None:
        """Check if exit conditions are met. Returns exit price or None."""
        if exit_rule is None:
            return None

        pip = self.config.pip_value

        # Stop loss
        if exit_rule.stop_loss_pips is not None:
            sl_distance = exit_rule.stop_loss_pips * pip
            if position == 1 and bar_low <= entry_price - sl_distance:
                return entry_price - sl_distance
            elif position == -1 and bar_high >= entry_price + sl_distance:
                return entry_price + sl_distance

        # Take profit
        if exit_rule.take_profit_pips is not None:
            tp_distance = exit_rule.take_profit_pips * pip
            if position == 1 and bar_high >= entry_price + tp_distance:
                return entry_price + tp_distance
            elif position == -1 and bar_low <= entry_price - tp_distance:
                return entry_price - tp_distance

        # Exit after N bars
        if exit_rule.exit_after_bars is not None:
            if current_bar - entry_bar >= exit_rule.exit_after_bars:
                return bar_open

        # Exit condition tree
        if exit_rule.exit_condition is not None:
            signals = self._evaluate_tree(exit_rule.exit_condition, data, timestamps)
            if current_bar > 0 and signals[current_bar - 1]:
                return bar_open

        return None

    def _evaluate_tree(self, node: Node | None, data: dict[str, np.ndarray],
                       timestamps: np.ndarray | None = None) -> np.ndarray:
        """Evaluate an expression tree, returning a boolean array."""
        if node is None:
            return np.zeros(len(data["close"]), dtype=bool)

        n = len(data["close"])

        if node.node_type == NodeType.LOGICAL:
            child_results = [self._evaluate_tree(c, data, timestamps) for c in node.children]
            if node.value == LogicalOp.AND:
                result = child_results[0]
                for cr in child_results[1:]:
                    result = result & cr
                return result
            else:  # OR
                result = child_results[0]
                for cr in child_results[1:]:
                    result = result | cr
                return result

        elif node.node_type == NodeType.COMPARISON:
            left = self._evaluate_value(node.children[0], data, timestamps)
            right = self._evaluate_value(node.children[1], data, timestamps)

            # Handle NaN: comparison with NaN = False
            valid = ~(np.isnan(left) | np.isnan(right))

            if node.value == ComparisonOp.GT:
                return valid & (left > right)
            elif node.value == ComparisonOp.LT:
                return valid & (left < right)
            elif node.value == ComparisonOp.GTE:
                return valid & (left >= right)
            elif node.value == ComparisonOp.LTE:
                return valid & (left <= right)
            elif node.value == ComparisonOp.CROSSES_ABOVE:
                cross = np.zeros(n, dtype=bool)
                cross[1:] = valid[1:] & valid[:-1] & (left[1:] > right[1:]) & (left[:-1] <= right[:-1])
                return cross
            elif node.value == ComparisonOp.CROSSES_BELOW:
                cross = np.zeros(n, dtype=bool)
                cross[1:] = valid[1:] & valid[:-1] & (left[1:] < right[1:]) & (left[:-1] >= right[:-1])
                return cross

        return np.zeros(n, dtype=bool)

    def _evaluate_value(self, node: Node, data: dict[str, np.ndarray],
                        timestamps: np.ndarray | None = None) -> np.ndarray:
        """Evaluate a value node, returning a float array."""
        n = len(data["close"])

        if node.node_type == NodeType.INDICATOR:
            cache_key = f"{node.value}_{node.params}"
            if cache_key not in self._indicator_cache:
                self._indicator_cache[cache_key] = compute_indicator(
                    node.value, node.params,
                    data["open"], data["high"], data["low"], data["close"], data["volume"],
                )
            return self._indicator_cache[cache_key]

        elif node.node_type == NodeType.PRICE:
            price_map = {
                PriceField.OPEN: data["open"],
                PriceField.HIGH: data["high"],
                PriceField.LOW: data["low"],
                PriceField.CLOSE: data["close"],
                PriceField.VOLUME: data["volume"],
            }
            return price_map.get(node.value, data["close"]).astype(float)

        elif node.node_type == NodeType.CONSTANT:
            return np.full(n, node.value, dtype=float)

        elif node.node_type == NodeType.TIMEVALUE:
            if timestamps is not None:
                import pandas as pd
                dt_index = pd.DatetimeIndex(timestamps)
                if node.value == TimeValue.HOUR:
                    return dt_index.hour.to_numpy(dtype=float)
                elif node.value == TimeValue.DAY_OF_WEEK:
                    return dt_index.dayofweek.to_numpy(dtype=float)
                elif node.value == TimeValue.DAY_OF_MONTH:
                    return dt_index.day.to_numpy(dtype=float)
                elif node.value == TimeValue.MONTH:
                    return dt_index.month.to_numpy(dtype=float)
            return np.zeros(n, dtype=float)

        return np.zeros(n, dtype=float)
