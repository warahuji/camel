"""Tests for core strategy genome and building blocks."""

import numpy as np
import pytest

from strategyquant.core.building_blocks import (
    INDICATORS,
    compute_indicator,
    random_comparison_node,
    random_condition_tree,
    random_indicator_node,
)
from strategyquant.core.genome import (
    ComparisonOp,
    LogicalOp,
    Node,
    NodeType,
    Strategy,
    get_random_subtree,
)
from strategyquant.core.strategy_builder import StrategyBuilderConfig, build_random_strategy
from strategyquant.data.data_manager import generate_synthetic_data
from strategyquant.engine.backtester import Backtester, BacktestConfig
from strategyquant.engine.gp_engine import GPConfig, GPEngine
from strategyquant.engine.robustness import MonteCarloConfig, run_monte_carlo


@pytest.fixture
def sample_data():
    return generate_synthetic_data(n_bars=1000, seed=42)


class TestGenome:
    def test_create_node(self):
        node = Node(node_type=NodeType.CONSTANT, value=42.0)
        assert node.value == 42.0
        assert node.depth() == 1
        assert node.size() == 1

    def test_logical_tree(self):
        left = Node(node_type=NodeType.CONSTANT, value=30.0)
        right = Node(node_type=NodeType.CONSTANT, value=70.0)
        comp = Node(node_type=NodeType.COMPARISON, value=ComparisonOp.GT, children=[left, right])
        assert comp.depth() == 2
        assert comp.size() == 3

    def test_strategy_pseudocode(self):
        strategy = build_random_strategy(name="Test")
        code = strategy.to_pseudocode()
        assert "Strategy: Test" in code
        assert "ENTRY LONG" in code

    def test_strategy_copy(self):
        s1 = build_random_strategy(name="Original")
        s2 = s1.copy()
        s2.name = "Copy"
        assert s1.name == "Original"
        assert s2.name == "Copy"


class TestBuildingBlocks:
    def test_all_indicators_compute(self, sample_data):
        for name, spec in INDICATORS.items():
            node = spec.create_node()
            result = compute_indicator(
                name, node.params,
                sample_data["open"], sample_data["high"],
                sample_data["low"], sample_data["close"],
                sample_data["volume"],
            )
            assert len(result) == 1000, f"{name} returned wrong length"
            assert not np.all(np.isnan(result)), f"{name} returned all NaN"

    def test_random_tree_generation(self):
        tree = random_condition_tree(max_depth=3)
        assert tree is not None
        assert tree.depth() <= 6  # max_depth is approximate

    def test_random_comparison(self):
        node = random_comparison_node()
        assert node.node_type == NodeType.COMPARISON
        assert len(node.children) == 2


class TestBacktester:
    def test_backtest_runs(self, sample_data):
        strategy = build_random_strategy(name="BT_Test")
        bt = Backtester(BacktestConfig(initial_capital=10000))
        result = bt.run(strategy, sample_data)
        assert result.initial_capital == 10000
        # Should complete without error

    def test_backtest_metrics(self, sample_data):
        strategy = build_random_strategy(name="Metrics_Test")
        bt = Backtester()
        result = bt.run(strategy, sample_data)
        result.compute_metrics()
        assert result.total_trades >= 0
        assert result.win_rate >= 0
        d = result.to_dict()
        assert "net_profit" in d


class TestGPEngine:
    def test_small_evolution(self, sample_data):
        config = GPConfig(population_size=10, generations=2)
        engine = GPEngine(config)
        bt = Backtester()
        population = engine.run(bt, sample_data)
        assert len(population) > 0
        assert population[0].fitness >= population[-1].fitness

    def test_island_model(self, sample_data):
        config = GPConfig(population_size=20, generations=2, num_islands=2, migration_interval=1)
        engine = GPEngine(config)
        bt = Backtester()
        population = engine.run(bt, sample_data)
        assert len(population) > 0


class TestMonteCarlo:
    def test_monte_carlo(self, sample_data):
        strategy = build_random_strategy()
        bt = Backtester()
        result = bt.run(strategy, sample_data)
        if result.total_trades > 0:
            mc = run_monte_carlo(result, MonteCarloConfig(num_simulations=20))
            assert len(mc.simulated_net_profits) > 0
