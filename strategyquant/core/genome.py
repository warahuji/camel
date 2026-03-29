"""Strategy Genome - Expression tree representation of trading strategies.

A strategy is represented as a tree of nodes where:
- Internal nodes are logical operators (AND, OR) or comparison operators (>, <, ==, crosses_above, crosses_below)
- Leaf nodes are indicator values, price values, or constants
- The tree evaluates to True/False for entry/exit signals
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class NodeType(Enum):
    """Types of nodes in the expression tree."""
    LOGICAL = "logical"         # AND, OR
    COMPARISON = "comparison"   # >, <, >=, <=, ==, crosses_above, crosses_below
    INDICATOR = "indicator"     # RSI, SMA, EMA, CCI, etc.
    PRICE = "price"             # Open, High, Low, Close, Volume
    CONSTANT = "constant"       # Numeric constant
    TIMEVALUE = "timevalue"     # Hour, DayOfWeek, etc.


class LogicalOp(Enum):
    AND = "AND"
    OR = "OR"


class ComparisonOp(Enum):
    GT = ">"
    LT = "<"
    GTE = ">="
    LTE = "<="
    CROSSES_ABOVE = "crosses_above"
    CROSSES_BELOW = "crosses_below"


class PriceField(Enum):
    OPEN = "open"
    HIGH = "high"
    LOW = "low"
    CLOSE = "close"
    VOLUME = "volume"


class TimeValue(Enum):
    HOUR = "hour"
    DAY_OF_WEEK = "day_of_week"
    DAY_OF_MONTH = "day_of_month"
    MONTH = "month"


@dataclass
class Node:
    """A single node in the expression tree."""
    node_type: NodeType
    value: Any = None
    params: dict[str, Any] = field(default_factory=dict)
    children: list[Node] = field(default_factory=list)

    def depth(self) -> int:
        if not self.children:
            return 1
        return 1 + max(c.depth() for c in self.children)

    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children)

    def copy(self) -> Node:
        return copy.deepcopy(self)

    def to_string(self, indent: int = 0) -> str:
        prefix = "  " * indent
        if self.node_type == NodeType.LOGICAL:
            op = self.value.value
            parts = [f"{prefix}{op}"]
            for child in self.children:
                parts.append(child.to_string(indent + 1))
            return "\n".join(parts)
        elif self.node_type == NodeType.COMPARISON:
            left = self.children[0].to_string(0) if self.children else "?"
            right = self.children[1].to_string(0) if len(self.children) > 1 else "?"
            return f"{prefix}{left} {self.value.value} {right}"
        elif self.node_type == NodeType.INDICATOR:
            params_str = ", ".join(f"{k}={v}" for k, v in self.params.items())
            return f"{prefix}{self.value}({params_str})"
        elif self.node_type == NodeType.PRICE:
            return f"{prefix}{self.value.value}"
        elif self.node_type == NodeType.CONSTANT:
            return f"{prefix}{self.value}"
        elif self.node_type == NodeType.TIMEVALUE:
            return f"{prefix}{self.value.value}"
        return f"{prefix}???"

    def __repr__(self) -> str:
        return self.to_string()


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"


class PositionSide(Enum):
    LONG = "long"
    SHORT = "short"


@dataclass
class ExitRule:
    """Exit rule configuration."""
    stop_loss_pips: float | None = None
    take_profit_pips: float | None = None
    trailing_stop_pips: float | None = None
    exit_after_bars: int | None = None
    exit_condition: Node | None = None


@dataclass
class Strategy:
    """A complete trading strategy represented as expression trees."""
    name: str = ""
    entry_long: Node | None = None
    entry_short: Node | None = None
    exit_long: ExitRule = field(default_factory=ExitRule)
    exit_short: ExitRule = field(default_factory=ExitRule)
    order_type: OrderType = OrderType.MARKET
    position_size: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def complexity(self) -> int:
        total = 0
        if self.entry_long:
            total += self.entry_long.size()
        if self.entry_short:
            total += self.entry_short.size()
        if self.exit_long and self.exit_long.exit_condition:
            total += self.exit_long.exit_condition.size()
        if self.exit_short and self.exit_short.exit_condition:
            total += self.exit_short.exit_condition.size()
        return total

    def to_pseudocode(self) -> str:
        lines = [f"Strategy: {self.name}", ""]
        if self.entry_long:
            lines.append("ENTRY LONG:")
            lines.append(self.entry_long.to_string(1))
            lines.append("")
        if self.entry_short:
            lines.append("ENTRY SHORT:")
            lines.append(self.entry_short.to_string(1))
            lines.append("")
        for side, exit_rule in [("LONG", self.exit_long), ("SHORT", self.exit_short)]:
            exit_parts = []
            if exit_rule.stop_loss_pips:
                exit_parts.append(f"SL={exit_rule.stop_loss_pips} pips")
            if exit_rule.take_profit_pips:
                exit_parts.append(f"TP={exit_rule.take_profit_pips} pips")
            if exit_rule.trailing_stop_pips:
                exit_parts.append(f"Trail={exit_rule.trailing_stop_pips} pips")
            if exit_rule.exit_after_bars:
                exit_parts.append(f"ExitAfter={exit_rule.exit_after_bars} bars")
            if exit_parts:
                lines.append(f"EXIT {side}: {', '.join(exit_parts)}")
            if exit_rule.exit_condition:
                lines.append(f"EXIT {side} CONDITION:")
                lines.append(exit_rule.exit_condition.to_string(1))
            lines.append("")
        return "\n".join(lines)

    def copy(self) -> Strategy:
        return copy.deepcopy(self)


def get_random_subtree(node: Node) -> tuple[Node, Node | None, int]:
    """Select a random subtree. Returns (selected_node, parent, child_index)."""
    nodes: list[tuple[Node, Node | None, int]] = []

    def _collect(n: Node, parent: Node | None, idx: int) -> None:
        nodes.append((n, parent, idx))
        for i, child in enumerate(n.children):
            _collect(child, n, i)

    _collect(node, None, 0)
    return random.choice(nodes)


def swap_subtree(tree: Node, target: Node, parent: Node | None, child_idx: int, new_subtree: Node) -> Node:
    """Replace a subtree in the tree with a new subtree."""
    if parent is None:
        return new_subtree
    parent.children[child_idx] = new_subtree
    return tree
