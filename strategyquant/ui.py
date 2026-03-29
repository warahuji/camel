"""StrategyQuant X - Web UI (Streamlit)"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from strategyquant.core.building_blocks import INDICATORS
from strategyquant.core.strategy_builder import StrategyBuilderConfig
from strategyquant.data.data_manager import generate_synthetic_data, load_csv
from strategyquant.engine.backtester import BacktestConfig, Backtester
from strategyquant.engine.gp_engine import GPConfig
from strategyquant.engine.robustness import MonteCarloConfig, WalkForwardConfig
from strategyquant.engine.workflow import FilterCriteria, StrategyResult, Workflow, WorkflowConfig

# =============================================================================
# Page Config
# =============================================================================
st.set_page_config(
    page_title="StrategyQuant X",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# State
# =============================================================================
if "results" not in st.session_state:
    st.session_state.results = []
if "running" not in st.session_state:
    st.session_state.running = False
if "data" not in st.session_state:
    st.session_state.data = None
if "log" not in st.session_state:
    st.session_state.log = []

# =============================================================================
# Sidebar
# =============================================================================
st.sidebar.title("StrategyQuant X")
st.sidebar.markdown("*Automated Strategy Generator*")
st.sidebar.divider()

page = st.sidebar.radio("Navigation", ["Builder", "Results", "Strategy Detail"])

# =============================================================================
# Builder Page
# =============================================================================
if page == "Builder":
    st.title("Strategy Builder")

    # --- Data Source ---
    st.header("1. Data Source")
    col1, col2 = st.columns(2)

    with col1:
        data_source = st.selectbox("Data Source", ["Synthetic (Demo)", "CSV File"])

    if data_source == "Synthetic (Demo)":
        with col2:
            n_bars = st.slider("Number of Bars", 1000, 20000, 5000, 500)
        with col1:
            volatility = st.slider("Volatility", 0.0005, 0.005, 0.001, 0.0005, format="%.4f")
            seed = st.number_input("Random Seed", 0, 9999, 42)
    else:
        uploaded_file = st.file_uploader("Upload CSV (OHLCV)", type=["csv"])

    # --- Building Blocks ---
    st.header("2. Building Blocks")
    all_indicators = list(INDICATORS.keys())
    categories = {}
    for name, spec in INDICATORS.items():
        cat = spec.category
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(name)

    selected_indicators = []
    cols = st.columns(len(categories))
    for i, (cat, inds) in enumerate(categories.items()):
        with cols[i]:
            st.subheader(cat.capitalize())
            for ind in inds:
                if st.checkbox(ind, value=True, key=f"ind_{ind}"):
                    selected_indicators.append(ind)

    # --- GP Settings ---
    st.header("3. Evolution Settings")
    col1, col2, col3 = st.columns(3)

    with col1:
        mode = st.selectbox("Mode", ["genetic", "random"])
        population = st.slider("Population Size", 20, 500, 100, 10)
        generations = st.slider("Generations", 5, 200, 30, 5)

    with col2:
        crossover_rate = st.slider("Crossover Rate", 0.1, 0.9, 0.7, 0.05)
        mutation_rate = st.slider("Mutation Rate", 0.05, 0.5, 0.2, 0.05)
        tournament_size = st.slider("Tournament Size", 2, 10, 5)

    with col3:
        num_islands = st.slider("Islands", 1, 5, 1)
        max_tree_depth = st.slider("Max Tree Depth", 2, 5, 3)
        max_results = st.slider("Max Results", 3, 30, 10)

    # --- Filter Criteria ---
    st.header("4. Filter Criteria")
    col1, col2, col3 = st.columns(3)

    with col1:
        min_trades = st.number_input("Min Trades", 5, 500, 30)
        min_profit_factor = st.number_input("Min Profit Factor", 1.0, 5.0, 1.2, 0.1)

    with col2:
        max_drawdown_pct = st.number_input("Max Drawdown %", 0.05, 1.0, 0.3, 0.05)
        min_sharpe = st.number_input("Min Sharpe Ratio", 0.0, 5.0, 0.5, 0.1)

    with col3:
        min_win_rate = st.number_input("Min Win Rate", 0.0, 1.0, 0.35, 0.05)
        run_robustness = st.checkbox("Run Robustness Tests", value=True)

    # --- Backtest Settings ---
    st.header("5. Backtest Settings")
    col1, col2 = st.columns(2)
    with col1:
        initial_capital = st.number_input("Initial Capital", 1000, 1000000, 10000, 1000)
        spread_pips = st.number_input("Spread (pips)", 0.0, 10.0, 1.0, 0.5)
    with col2:
        sl_range = st.slider("Stop Loss Range (pips)", 5, 200, (10, 100))
        tp_range = st.slider("Take Profit Range (pips)", 5, 400, (10, 200))

    # --- Run Button ---
    st.divider()

    if st.button("Run Strategy Generation", type="primary", use_container_width=True):
        # Load data
        if data_source == "Synthetic (Demo)":
            data = generate_synthetic_data(n_bars=n_bars, volatility=volatility, seed=seed)
            timestamps = None
        else:
            if uploaded_file is None:
                st.error("Please upload a CSV file.")
                st.stop()
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
                f.write(uploaded_file.read())
                tmp_path = f.name
            data, timestamps = load_csv(tmp_path)

        st.session_state.data = data

        # Configure
        builder_config = StrategyBuilderConfig(
            max_tree_depth=max_tree_depth,
            allowed_indicators=selected_indicators if selected_indicators else None,
            stop_loss_range=(float(sl_range[0]), float(sl_range[1])),
            take_profit_range=(float(tp_range[0]), float(tp_range[1])),
        )

        gp_config = GPConfig(
            population_size=population,
            generations=generations,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
            reproduction_rate=max(0.0, 1.0 - crossover_rate - mutation_rate),
            tournament_size=tournament_size,
            num_islands=num_islands,
            max_tree_depth=max_tree_depth,
            builder_config=builder_config,
        )

        wf_config = WorkflowConfig(
            mode=mode,
            gp_config=gp_config,
            builder_config=builder_config,
            backtest_config=BacktestConfig(
                initial_capital=initial_capital,
                spread_pips=spread_pips,
            ),
            filter_criteria=FilterCriteria(
                min_trades=min_trades,
                min_profit_factor=min_profit_factor,
                max_drawdown_pct=max_drawdown_pct,
                min_sharpe=min_sharpe,
                min_win_rate=min_win_rate,
            ),
            run_robustness=run_robustness,
            max_results=max_results,
            num_random_strategies=population * generations if mode == "random" else 10000,
        )

        # Run
        progress_bar = st.progress(0, text="Starting...")
        status_text = st.empty()

        def on_progress(msg: str, pct: float) -> None:
            progress_bar.progress(min(pct, 1.0), text=msg)

        workflow = Workflow(wf_config)
        ts = timestamps if data_source != "Synthetic (Demo)" else None
        results = workflow.run(data, ts, progress_callback=on_progress)

        st.session_state.results = results
        progress_bar.progress(1.0, text="Complete!")
        st.success(f"Found {len(results)} strategies!")
        st.balloons()

# =============================================================================
# Results Page
# =============================================================================
elif page == "Results":
    st.title("Results Databank")

    results = st.session_state.results
    if not results:
        st.info("No results yet. Run the Builder first.")
        st.stop()

    # Summary table
    rows = []
    for r in results:
        row = {
            "Rank": r.rank,
            "Name": r.strategy.name,
            "Net Profit": f"{r.backtest.net_profit:,.2f}",
            "Trades": r.backtest.total_trades,
            "Win Rate": f"{r.backtest.win_rate:.1%}",
            "Sharpe": f"{r.backtest.sharpe_ratio:.2f}",
            "Profit Factor": f"{r.backtest.profit_factor:.2f}",
            "Max DD%": f"{r.backtest.max_drawdown_pct:.1%}",
            "Return/DD": f"{r.backtest.return_dd_ratio:.2f}",
            "Robust": "Yes" if (r.robustness and r.robustness.passed) else "No",
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Equity curves comparison
    st.subheader("Equity Curves")
    fig = go.Figure()
    for r in results[:5]:  # Top 5
        if len(r.backtest.equity_curve) > 0:
            fig.add_trace(go.Scatter(
                y=r.backtest.equity_curve,
                name=f"#{r.rank} {r.strategy.name}",
                mode="lines",
            ))
    fig.update_layout(
        title="Top 5 Equity Curves",
        xaxis_title="Trade #",
        yaxis_title="Equity",
        template="plotly_dark",
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Performance comparison bar chart
    st.subheader("Performance Comparison")
    metric = st.selectbox("Metric", ["Sharpe Ratio", "Profit Factor", "Win Rate", "Net Profit", "Return/DD"])
    metric_map = {
        "Sharpe Ratio": "sharpe_ratio",
        "Profit Factor": "profit_factor",
        "Win Rate": "win_rate",
        "Net Profit": "net_profit",
        "Return/DD": "return_dd_ratio",
    }
    attr = metric_map[metric]
    values = [getattr(r.backtest, attr) for r in results]
    names = [f"#{r.rank}" for r in results]

    fig2 = go.Figure(go.Bar(
        x=names, y=values,
        marker_color=["#00cc96" if (r.robustness and r.robustness.passed) else "#ef553b" for r in results],
    ))
    fig2.update_layout(
        title=f"{metric} by Strategy",
        template="plotly_dark",
        height=400,
    )
    st.plotly_chart(fig2, use_container_width=True)

# =============================================================================
# Strategy Detail Page
# =============================================================================
elif page == "Strategy Detail":
    st.title("Strategy Detail")

    results = st.session_state.results
    if not results:
        st.info("No results yet. Run the Builder first.")
        st.stop()

    strategy_names = [f"#{r.rank} {r.strategy.name}" for r in results]
    selected = st.selectbox("Select Strategy", strategy_names)
    idx = strategy_names.index(selected)
    r = results[idx]

    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Net Profit", f"{r.backtest.net_profit:,.2f}")
    col2.metric("Win Rate", f"{r.backtest.win_rate:.1%}")
    col3.metric("Sharpe Ratio", f"{r.backtest.sharpe_ratio:.2f}")
    col4.metric("Profit Factor", f"{r.backtest.profit_factor:.2f}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Trades", r.backtest.total_trades)
    col2.metric("Max Drawdown", f"{r.backtest.max_drawdown_pct:.1%}")
    col3.metric("Return/DD", f"{r.backtest.return_dd_ratio:.2f}")
    col4.metric("Max Consec. Losses", r.backtest.max_consecutive_losses)

    # Equity curve
    st.subheader("Equity Curve")
    if len(r.backtest.equity_curve) > 0:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=r.backtest.equity_curve,
            mode="lines",
            line=dict(color="#00cc96", width=2),
            name="Equity",
        ))
        # Drawdown
        peak = np.maximum.accumulate(r.backtest.equity_curve)
        dd = peak - r.backtest.equity_curve
        fig.add_trace(go.Scatter(
            y=-dd,
            mode="lines",
            fill="tozeroy",
            line=dict(color="#ef553b", width=1),
            name="Drawdown",
            yaxis="y2",
        ))
        fig.update_layout(
            template="plotly_dark",
            height=450,
            yaxis=dict(title="Equity"),
            yaxis2=dict(title="Drawdown", overlaying="y", side="right"),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Trade distribution
    st.subheader("Trade Distribution")
    if r.backtest.trades:
        pnls = [t.pnl for t in r.backtest.trades]
        fig3 = go.Figure(go.Histogram(
            x=pnls,
            nbinsx=30,
            marker_color=["#00cc96" if p > 0 else "#ef553b" for p in sorted(pnls)],
        ))
        fig3.update_layout(
            title="P&L Distribution",
            xaxis_title="P&L",
            yaxis_title="Count",
            template="plotly_dark",
            height=350,
        )
        st.plotly_chart(fig3, use_container_width=True)

    # Robustness
    if r.robustness:
        st.subheader("Robustness Tests")
        robust_status = "PASSED" if r.robustness.passed else "FAILED"
        st.markdown(f"**Overall: {robust_status}**")

        col1, col2 = st.columns(2)

        if r.robustness.monte_carlo:
            mc = r.robustness.monte_carlo
            with col1:
                st.markdown("**Monte Carlo Simulation**")
                st.write(f"Probability of Profit: {mc.probability_of_profit:.1%}")
                st.write(f"Net Profit CI: [{mc.net_profit_ci[0]:,.2f}, {mc.net_profit_ci[1]:,.2f}]")
                st.write(f"Max DD CI: [{mc.max_drawdown_ci[0]:,.2f}, {mc.max_drawdown_ci[1]:,.2f}]")

                if mc.simulated_net_profits:
                    fig_mc = go.Figure(go.Histogram(
                        x=mc.simulated_net_profits,
                        nbinsx=30,
                        marker_color="#636efa",
                    ))
                    fig_mc.update_layout(
                        title="MC Net Profit Distribution",
                        template="plotly_dark",
                        height=300,
                    )
                    st.plotly_chart(fig_mc, use_container_width=True)

        if r.robustness.walk_forward:
            wf = r.robustness.walk_forward
            with col2:
                st.markdown("**Walk-Forward Analysis**")
                st.write(f"Overall Efficiency: {wf.overall_efficiency:.2f}")
                st.write(f"OOS Net Profit: {wf.overall_oos_net_profit:,.2f}")
                st.write(f"Passed: {'Yes' if wf.passed else 'No'}")

                if wf.windows:
                    wf_data = []
                    for w in wf.windows:
                        wf_data.append({
                            "Window": w.window_idx + 1,
                            "IS Profit": f"{w.is_fitness:,.2f}" if w.is_result else "-",
                            "OOS Profit": f"{w.oos_fitness:,.2f}" if w.oos_result else "-",
                            "Efficiency": f"{w.efficiency:.2f}",
                        })
                    st.dataframe(pd.DataFrame(wf_data), hide_index=True)

    # Strategy Logic
    st.subheader("Strategy Logic (Pseudocode)")
    st.code(r.strategy.to_pseudocode(), language="text")

    # Export
    st.subheader("Export")
    strategy_json = json.dumps(r.to_dict(), indent=2, default=str)
    st.download_button(
        label="Download Strategy (JSON)",
        data=strategy_json,
        file_name=f"{r.strategy.name}.json",
        mime="application/json",
    )
