"""Strategy Builder - Generates random trading strategies from building blocks."""

from __future__ import annotations

import random
from typing import Any

from .building_blocks import random_condition_tree
from .genome import ExitRule, OrderType, Strategy


class StrategyBuilderConfig:
    """Configuration for the strategy builder."""

    def __init__(
        self,
        max_tree_depth: int = 3,
        allowed_indicators: list[str] | None = None,
        allow_short: bool = True,
        stop_loss_range: tuple[float, float] = (10.0, 100.0),
        take_profit_range: tuple[float, float] = (10.0, 200.0),
        trailing_stop_range: tuple[float, float] = (10.0, 50.0),
        exit_after_bars_range: tuple[int, int] = (5, 50),
        use_trailing_stop_prob: float = 0.3,
        use_exit_after_bars_prob: float = 0.3,
        use_exit_condition_prob: float = 0.2,
    ):
        self.max_tree_depth = max_tree_depth
        self.allowed_indicators = allowed_indicators
        self.allow_short = allow_short
        self.stop_loss_range = stop_loss_range
        self.take_profit_range = take_profit_range
        self.trailing_stop_range = trailing_stop_range
        self.exit_after_bars_range = exit_after_bars_range
        self.use_trailing_stop_prob = use_trailing_stop_prob
        self.use_exit_after_bars_prob = use_exit_after_bars_prob
        self.use_exit_condition_prob = use_exit_condition_prob


def build_random_strategy(config: StrategyBuilderConfig | None = None, name: str = "") -> Strategy:
    """Generate a completely random trading strategy."""
    if config is None:
        config = StrategyBuilderConfig()

    entry_long = random_condition_tree(
        max_depth=config.max_tree_depth,
        allowed_indicators=config.allowed_indicators,
    )

    entry_short = None
    if config.allow_short:
        entry_short = random_condition_tree(
            max_depth=config.max_tree_depth,
            allowed_indicators=config.allowed_indicators,
        )

    exit_long = _build_exit_rule(config)
    exit_short = _build_exit_rule(config) if config.allow_short else ExitRule()

    return Strategy(
        name=name or f"Strategy_{random.randint(10000, 99999)}",
        entry_long=entry_long,
        entry_short=entry_short,
        exit_long=exit_long,
        exit_short=exit_short,
        order_type=OrderType.MARKET,
    )


def _build_exit_rule(config: StrategyBuilderConfig) -> ExitRule:
    """Build a random exit rule."""
    sl = round(random.uniform(*config.stop_loss_range), 1)
    tp = round(random.uniform(*config.take_profit_range), 1)

    trailing = None
    if random.random() < config.use_trailing_stop_prob:
        trailing = round(random.uniform(*config.trailing_stop_range), 1)

    exit_bars = None
    if random.random() < config.use_exit_after_bars_prob:
        exit_bars = random.randint(*config.exit_after_bars_range)

    exit_cond = None
    if random.random() < config.use_exit_condition_prob:
        exit_cond = random_condition_tree(
            max_depth=2,
            allowed_indicators=config.allowed_indicators,
        )

    return ExitRule(
        stop_loss_pips=sl,
        take_profit_pips=tp,
        trailing_stop_pips=trailing,
        exit_after_bars=exit_bars,
        exit_condition=exit_cond,
    )
