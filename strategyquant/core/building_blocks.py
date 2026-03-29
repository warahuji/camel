"""Building Blocks - Catalog of technical indicators, conditions, and operators.

Defines the available components that can be used to construct trading strategies.
Each indicator has parameter ranges for random generation and genetic mutation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .genome import (
    ComparisonOp,
    LogicalOp,
    Node,
    NodeType,
    PriceField,
    TimeValue,
)


@dataclass
class ParameterSpec:
    """Specification for an indicator parameter."""
    name: str
    min_value: float
    max_value: float
    step: float = 1.0
    default: float = 14.0

    def random_value(self) -> float:
        steps = int((self.max_value - self.min_value) / self.step)
        return self.min_value + random.randint(0, steps) * self.step


@dataclass
class IndicatorSpec:
    """Specification for a technical indicator."""
    name: str
    params: list[ParameterSpec] = field(default_factory=list)
    output_range: tuple[float, float] | None = None  # e.g. (0, 100) for RSI
    category: str = "trend"

    def create_node(self) -> Node:
        param_values = {p.name: p.random_value() for p in self.params}
        return Node(
            node_type=NodeType.INDICATOR,
            value=self.name,
            params=param_values,
        )


# --- Indicator Catalog ---

INDICATORS: dict[str, IndicatorSpec] = {
    "SMA": IndicatorSpec(
        name="SMA",
        params=[
            ParameterSpec("source", 0, 4, 1, 3),  # 0=O,1=H,2=L,3=C,4=V
            ParameterSpec("period", 5, 200, 1, 20),
        ],
        category="trend",
    ),
    "EMA": IndicatorSpec(
        name="EMA",
        params=[
            ParameterSpec("source", 0, 4, 1, 3),
            ParameterSpec("period", 5, 200, 1, 20),
        ],
        category="trend",
    ),
    "RSI": IndicatorSpec(
        name="RSI",
        params=[
            ParameterSpec("period", 2, 50, 1, 14),
        ],
        output_range=(0, 100),
        category="oscillator",
    ),
    "CCI": IndicatorSpec(
        name="CCI",
        params=[
            ParameterSpec("period", 5, 50, 1, 20),
        ],
        output_range=(-300, 300),
        category="oscillator",
    ),
    "Stochastic_K": IndicatorSpec(
        name="Stochastic_K",
        params=[
            ParameterSpec("k_period", 5, 21, 1, 14),
            ParameterSpec("d_period", 3, 7, 1, 3),
            ParameterSpec("slowing", 1, 5, 1, 3),
        ],
        output_range=(0, 100),
        category="oscillator",
    ),
    "MACD": IndicatorSpec(
        name="MACD",
        params=[
            ParameterSpec("fast_period", 5, 20, 1, 12),
            ParameterSpec("slow_period", 15, 40, 1, 26),
            ParameterSpec("signal_period", 5, 15, 1, 9),
        ],
        category="oscillator",
    ),
    "MACD_Signal": IndicatorSpec(
        name="MACD_Signal",
        params=[
            ParameterSpec("fast_period", 5, 20, 1, 12),
            ParameterSpec("slow_period", 15, 40, 1, 26),
            ParameterSpec("signal_period", 5, 15, 1, 9),
        ],
        category="oscillator",
    ),
    "BollingerBand_Upper": IndicatorSpec(
        name="BollingerBand_Upper",
        params=[
            ParameterSpec("period", 10, 50, 1, 20),
            ParameterSpec("std_dev", 1.0, 3.0, 0.5, 2.0),
        ],
        category="volatility",
    ),
    "BollingerBand_Lower": IndicatorSpec(
        name="BollingerBand_Lower",
        params=[
            ParameterSpec("period", 10, 50, 1, 20),
            ParameterSpec("std_dev", 1.0, 3.0, 0.5, 2.0),
        ],
        category="volatility",
    ),
    "ATR": IndicatorSpec(
        name="ATR",
        params=[
            ParameterSpec("period", 5, 50, 1, 14),
        ],
        category="volatility",
    ),
    "ADX": IndicatorSpec(
        name="ADX",
        params=[
            ParameterSpec("period", 5, 50, 1, 14),
        ],
        output_range=(0, 100),
        category="trend",
    ),
    "WilliamsR": IndicatorSpec(
        name="WilliamsR",
        params=[
            ParameterSpec("period", 5, 30, 1, 14),
        ],
        output_range=(-100, 0),
        category="oscillator",
    ),
    "MOM": IndicatorSpec(
        name="MOM",
        params=[
            ParameterSpec("period", 5, 30, 1, 10),
        ],
        category="oscillator",
    ),
    "ROC": IndicatorSpec(
        name="ROC",
        params=[
            ParameterSpec("period", 5, 30, 1, 10),
        ],
        category="oscillator",
    ),
}


def compute_indicator(name: str, params: dict[str, Any],
                      open_: np.ndarray, high: np.ndarray, low: np.ndarray,
                      close: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """Compute indicator values from OHLCV data. Returns numpy array."""
    source_map = {0: open_, 1: high, 2: low, 3: close, 4: volume}

    if name == "SMA":
        src = source_map.get(int(params.get("source", 3)), close)
        period = int(params["period"])
        return _sma(src, period)

    elif name == "EMA":
        src = source_map.get(int(params.get("source", 3)), close)
        period = int(params["period"])
        return _ema(src, period)

    elif name == "RSI":
        period = int(params["period"])
        return _rsi(close, period)

    elif name == "CCI":
        period = int(params["period"])
        return _cci(high, low, close, period)

    elif name == "Stochastic_K":
        k = int(params["k_period"])
        d = int(params.get("d_period", 3))
        slowing = int(params.get("slowing", 3))
        return _stochastic_k(high, low, close, k, slowing)

    elif name == "MACD":
        fast = int(params["fast_period"])
        slow = int(params["slow_period"])
        return _ema(close, fast) - _ema(close, slow)

    elif name == "MACD_Signal":
        fast = int(params["fast_period"])
        slow = int(params["slow_period"])
        sig = int(params["signal_period"])
        macd_line = _ema(close, fast) - _ema(close, slow)
        return _ema(macd_line, sig)

    elif name == "BollingerBand_Upper":
        period = int(params["period"])
        std = float(params["std_dev"])
        sma = _sma(close, period)
        std_arr = _rolling_std(close, period)
        return sma + std * std_arr

    elif name == "BollingerBand_Lower":
        period = int(params["period"])
        std = float(params["std_dev"])
        sma = _sma(close, period)
        std_arr = _rolling_std(close, period)
        return sma - std * std_arr

    elif name == "ATR":
        period = int(params["period"])
        return _atr(high, low, close, period)

    elif name == "ADX":
        period = int(params["period"])
        return _adx(high, low, close, period)

    elif name == "WilliamsR":
        period = int(params["period"])
        return _williams_r(high, low, close, period)

    elif name == "MOM":
        period = int(params["period"])
        result = np.full_like(close, np.nan)
        result[period:] = close[period:] - close[:-period]
        return result

    elif name == "ROC":
        period = int(params["period"])
        result = np.full_like(close, np.nan)
        mask = close[:-period] != 0
        result[period:] = np.where(
            mask, (close[period:] - close[:-period]) / close[:-period] * 100, np.nan
        )
        return result

    raise ValueError(f"Unknown indicator: {name}")


# --- Helper functions (vectorized with NumPy) ---

def _sma(data: np.ndarray, period: int) -> np.ndarray:
    result = np.full_like(data, np.nan, dtype=float)
    if len(data) < period:
        return result
    cumsum = np.cumsum(data, dtype=float)
    cumsum[period:] = cumsum[period:] - cumsum[:-period]
    result[period - 1:] = cumsum[period - 1:] / period
    return result


def _ema(data: np.ndarray, period: int) -> np.ndarray:
    result = np.full_like(data, np.nan, dtype=float)
    if len(data) < period:
        return result
    alpha = 2.0 / (period + 1)
    # Find first valid (non-NaN) window of `period` values
    start = -1
    for i in range(len(data) - period + 1):
        window = data[i:i + period]
        if not np.any(np.isnan(window)):
            start = i + period - 1
            result[start] = np.mean(window)
            break
    if start == -1:
        return result
    for i in range(start + 1, len(data)):
        if np.isnan(data[i]):
            continue
        if np.isnan(result[i - 1]):
            result[i] = data[i]
        else:
            result[i] = alpha * data[i] + (1 - alpha) * result[i - 1]
    return result


def _rsi(close: np.ndarray, period: int) -> np.ndarray:
    result = np.full_like(close, np.nan, dtype=float)
    if len(close) < period + 1:
        return result
    deltas = np.diff(close)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])

    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            result[i + 1] = 100.0
        else:
            rs = avg_gain / avg_loss
            result[i + 1] = 100.0 - (100.0 / (1.0 + rs))
    return result


def _cci(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    tp = (high + low + close) / 3.0
    sma = _sma(tp, period)
    mad = np.full_like(close, np.nan, dtype=float)
    for i in range(period - 1, len(tp)):
        mad[i] = np.mean(np.abs(tp[i - period + 1:i + 1] - sma[i]))
    result = np.full_like(close, np.nan, dtype=float)
    mask = mad != 0
    result[mask] = (tp[mask] - sma[mask]) / (0.015 * mad[mask])
    return result


def _stochastic_k(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                   k_period: int, slowing: int) -> np.ndarray:
    raw_k = np.full_like(close, np.nan, dtype=float)
    for i in range(k_period - 1, len(close)):
        hh = np.max(high[i - k_period + 1:i + 1])
        ll = np.min(low[i - k_period + 1:i + 1])
        if hh - ll == 0:
            raw_k[i] = 50.0
        else:
            raw_k[i] = (close[i] - ll) / (hh - ll) * 100.0
    if slowing > 1:
        # Rolling mean ignoring NaN
        result = np.full_like(close, np.nan, dtype=float)
        for i in range(k_period - 1 + slowing - 1, len(close)):
            window = raw_k[i - slowing + 1:i + 1]
            if not np.any(np.isnan(window)):
                result[i] = np.mean(window)
        return result
    return raw_k


def _rolling_std(data: np.ndarray, period: int) -> np.ndarray:
    result = np.full_like(data, np.nan, dtype=float)
    for i in range(period - 1, len(data)):
        result[i] = np.std(data[i - period + 1:i + 1], ddof=0)
    return result


def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    tr = np.zeros_like(close, dtype=float)
    tr[0] = high[0] - low[0]
    for i in range(1, len(close)):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    return _ema(tr, period)


def _adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    n = len(close)
    plus_dm = np.zeros(n)
    minus_dm = np.zeros(n)
    for i in range(1, n):
        up = high[i] - high[i - 1]
        down = low[i - 1] - low[i]
        plus_dm[i] = up if (up > down and up > 0) else 0.0
        minus_dm[i] = down if (down > up and down > 0) else 0.0

    atr = _atr(high, low, close, period)
    smooth_plus = _ema(plus_dm, period)
    smooth_minus = _ema(minus_dm, period)

    plus_di = np.where(atr != 0, 100.0 * smooth_plus / atr, 0.0)
    minus_di = np.where(atr != 0, 100.0 * smooth_minus / atr, 0.0)

    dx = np.where(
        (plus_di + minus_di) != 0,
        100.0 * np.abs(plus_di - minus_di) / (plus_di + minus_di),
        0.0,
    )
    return _ema(dx, period)


def _williams_r(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    result = np.full_like(close, np.nan, dtype=float)
    for i in range(period - 1, len(close)):
        hh = np.max(high[i - period + 1:i + 1])
        ll = np.min(low[i - period + 1:i + 1])
        if hh - ll == 0:
            result[i] = -50.0
        else:
            result[i] = -100.0 * (hh - close[i]) / (hh - ll)
    return result


# --- Random Node Generators ---

def random_indicator_node(allowed: list[str] | None = None) -> Node:
    """Create a random indicator node."""
    pool = allowed or list(INDICATORS.keys())
    name = random.choice(pool)
    return INDICATORS[name].create_node()


def random_price_node() -> Node:
    return Node(node_type=NodeType.PRICE, value=random.choice(list(PriceField)))


def random_constant_node(low: float = 0.0, high: float = 100.0) -> Node:
    return Node(node_type=NodeType.CONSTANT, value=round(random.uniform(low, high), 2))


def random_time_node() -> Node:
    return Node(node_type=NodeType.TIMEVALUE, value=random.choice(list(TimeValue)))


def random_value_node(allowed_indicators: list[str] | None = None) -> Node:
    """Create a random value node (indicator, price, or constant)."""
    r = random.random()
    if r < 0.6:
        return random_indicator_node(allowed_indicators)
    elif r < 0.8:
        return random_price_node()
    else:
        return random_constant_node()


def random_comparison_node(allowed_indicators: list[str] | None = None) -> Node:
    """Create a random comparison: left_value OP right_value."""
    left = random_value_node(allowed_indicators)
    # If left is an indicator with known range, use appropriate constant
    right: Node
    if left.node_type == NodeType.INDICATOR and left.value in INDICATORS:
        spec = INDICATORS[left.value]
        if spec.output_range:
            right = random_constant_node(spec.output_range[0], spec.output_range[1])
        else:
            right = random_value_node(allowed_indicators)
    else:
        right = random_value_node(allowed_indicators)

    op = random.choice(list(ComparisonOp))
    return Node(node_type=NodeType.COMPARISON, value=op, children=[left, right])


def random_condition_tree(max_depth: int = 3, current_depth: int = 0,
                          allowed_indicators: list[str] | None = None) -> Node:
    """Generate a random condition tree."""
    if current_depth >= max_depth or (current_depth > 0 and random.random() < 0.4):
        return random_comparison_node(allowed_indicators)

    op = random.choice(list(LogicalOp))
    n_children = random.randint(2, 3)
    children = [
        random_condition_tree(max_depth, current_depth + 1, allowed_indicators)
        for _ in range(n_children)
    ]
    return Node(node_type=NodeType.LOGICAL, value=op, children=children)
