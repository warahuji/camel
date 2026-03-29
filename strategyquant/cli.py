"""CLI - Command-line interface for StrategyQuant X."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(
        description="StrategyQuant X - Automated trading strategy generator",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Generate command
    gen_parser = subparsers.add_parser("generate", help="Generate trading strategies")
    gen_parser.add_argument("--mode", choices=["genetic", "random"], default="genetic")
    gen_parser.add_argument("--data", type=str, help="Path to CSV data file")
    gen_parser.add_argument("--symbol", type=str, help="Yahoo Finance symbol to download")
    gen_parser.add_argument("--start", type=str, default="2020-01-01")
    gen_parser.add_argument("--end", type=str, default="2025-01-01")
    gen_parser.add_argument("--population", type=int, default=100)
    gen_parser.add_argument("--generations", type=int, default=50)
    gen_parser.add_argument("--random-count", type=int, default=10000)
    gen_parser.add_argument("--max-results", type=int, default=10)
    gen_parser.add_argument("--output", type=str, default="output")
    gen_parser.add_argument("--no-robustness", action="store_true")
    gen_parser.add_argument("--islands", type=int, default=1)

    # Backtest command
    bt_parser = subparsers.add_parser("backtest", help="Backtest a saved strategy")
    bt_parser.add_argument("--strategy", type=str, required=True, help="Path to strategy JSON")
    bt_parser.add_argument("--data", type=str, help="Path to CSV data file")

    # Demo command
    subparsers.add_parser("demo", help="Run a quick demo with synthetic data")

    args = parser.parse_args()

    if args.command == "generate":
        _run_generate(args)
    elif args.command == "backtest":
        _run_backtest(args)
    elif args.command == "demo":
        _run_demo()
    else:
        parser.print_help()


def _run_generate(args: argparse.Namespace) -> None:
    from .data.data_manager import download_yahoo, load_csv
    from .engine.gp_engine import GPConfig
    from .engine.workflow import Workflow, WorkflowConfig

    # Load data
    if args.data:
        data, timestamps = load_csv(args.data)
        print(f"Loaded {len(data['close'])} bars from {args.data}")
    elif args.symbol:
        data, timestamps = download_yahoo(args.symbol, args.start, args.end)
        print(f"Downloaded {len(data['close'])} bars for {args.symbol}")
    else:
        print("Error: --data or --symbol required")
        sys.exit(1)

    # Configure
    gp_config = GPConfig(
        population_size=args.population,
        generations=args.generations,
        num_islands=args.islands,
    )
    wf_config = WorkflowConfig(
        mode=args.mode,
        gp_config=gp_config,
        num_random_strategies=args.random_count,
        max_results=args.max_results,
        run_robustness=not args.no_robustness,
        output_dir=args.output,
    )

    def progress(msg: str, pct: float) -> None:
        bar = "=" * int(pct * 40) + "-" * (40 - int(pct * 40))
        print(f"\r[{bar}] {pct * 100:.0f}% {msg}", end="", flush=True)

    workflow = Workflow(wf_config)
    results = workflow.run(data, timestamps, progress_callback=progress)
    print()

    # Display results
    print(f"\n{'=' * 60}")
    print(f" Top {len(results)} Strategies")
    print(f"{'=' * 60}")
    for r in results:
        robust = ""
        if r.robustness:
            robust = " [ROBUST]" if r.robustness.passed else " [FRAGILE]"
        print(f"\n#{r.rank} {r.strategy.name}{robust}")
        print(f"  Net Profit: {r.backtest.net_profit:,.2f}")
        print(f"  Trades: {r.backtest.total_trades} | Win Rate: {r.backtest.win_rate:.1%}")
        print(f"  Sharpe: {r.backtest.sharpe_ratio:.2f} | PF: {r.backtest.profit_factor:.2f}")
        print(f"  Max DD: {r.backtest.max_drawdown_pct:.1%}")
        print(f"  Return/DD: {r.backtest.return_dd_ratio:.2f}")

    filepath = workflow.save_results()
    print(f"\nResults saved to: {filepath}")


def _run_backtest(args: argparse.Namespace) -> None:
    print("Backtest from saved strategy - not yet implemented")


def _run_demo() -> None:
    from .data.data_manager import generate_synthetic_data
    from .engine.gp_engine import GPConfig
    from .engine.workflow import Workflow, WorkflowConfig

    print("Running demo with synthetic data...")
    print("Generating 5000 bars of synthetic price data...\n")

    data = generate_synthetic_data(n_bars=5000, seed=42)

    gp_config = GPConfig(
        population_size=50,
        generations=10,
        num_islands=1,
    )
    wf_config = WorkflowConfig(
        mode="genetic",
        gp_config=gp_config,
        max_results=5,
        run_robustness=True,
    )

    def progress(msg: str, pct: float) -> None:
        bar = "=" * int(pct * 40) + "-" * (40 - int(pct * 40))
        print(f"\r[{bar}] {pct * 100:.0f}% {msg}", end="", flush=True)

    workflow = Workflow(wf_config)
    results = workflow.run(data, progress_callback=progress)
    print()

    print(f"\n{'=' * 60}")
    print(f" Demo Results: {len(results)} strategies found")
    print(f"{'=' * 60}")
    for r in results:
        robust = ""
        if r.robustness:
            robust = " [ROBUST]" if r.robustness.passed else " [FRAGILE]"
        print(f"\n#{r.rank} {r.strategy.name}{robust}")
        print(f"  Net Profit: {r.backtest.net_profit:,.2f}")
        print(f"  Trades: {r.backtest.total_trades} | Win Rate: {r.backtest.win_rate:.1%}")
        print(f"  Sharpe: {r.backtest.sharpe_ratio:.2f} | PF: {r.backtest.profit_factor:.2f}")
        print(f"  Max DD: {r.backtest.max_drawdown_pct:.1%}")
        if r.backtest.total_trades > 0:
            print(f"\n  Strategy Logic:")
            print(f"  {r.strategy.to_pseudocode()[:300]}")

    print("\nDemo complete!")


if __name__ == "__main__":
    main()
