import streamlit as st
import akshare as ak
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import date, timedelta
import os
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(page_title="二级市场量化回测平台", layout="wide")
st.title("二级市场线上量化平台")
st.caption("数据来源：新浪财经（ETF：不复权；个股：前复权）｜专业回测 + 滚动样本外验证")

st.sidebar.header("⚙️ 基础回测参数")

asset_type = st.sidebar.selectbox("标的类型", ["ETF", "A股个股"])
symbol = st.sidebar.text_input("证券代码", value="510300")

default_end = date.today()
default_start = default_end - timedelta(days=365 * 4)

start_date = st.sidebar.date_input("开始日期", value=default_start)
end_date = st.sidebar.date_input("结束日期", value=default_end)

fast_window = st.sidebar.number_input(
    "短期均线（日）", min_value=2, max_value=60, value=5
)
slow_window = st.sidebar.number_input(
    "长期均线（日）", min_value=5, max_value=250, value=20
)

initial_cash = st.sidebar.number_input(
    "初始资金（元）", min_value=1000, value=100000, step=10000
)
commission_rate = st.sidebar.number_input(
    "单边手续费率",
    min_value=0.0,
    max_value=0.01,
    value=0.0003,
    step=0.0001,
    format="%.4f"
)

st.sidebar.markdown("---")
st.sidebar.subheader("📊 参数网格对比")
run_compare = st.sidebar.checkbox("运行参数网格对比", value=True)
compare_fasts = st.sidebar.text_input(
    "短期参数（逗号分隔）", value="3,5,8,10,15"
)
compare_slows = st.sidebar.text_input(
    "长期参数（逗号分隔）", value="10,20,30,40,60"
)

st.sidebar.markdown("---")
st.sidebar.subheader("🧪 基础验证")
run_split = st.sidebar.checkbox("启用前后分段验证", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("🔁 多区间滚动验证")
run_rolling = st.sidebar.checkbox("启用滚动 Walk-forward", value=True)

rolling_train_days = st.sidebar.number_input(
    "训练窗口（交易日）",
    min_value=120,
    max_value=1200,
    value=500,
    step=50
)
rolling_test_days = st.sidebar.number_input(
    "测试窗口（交易日）",
    min_value=60,
    max_value=600,
    value=120,
    step=20
)
rolling_step_days = st.sidebar.number_input(
    "滚动步长（交易日）",
    min_value=20,
    max_value=400,
    value=60,
    step=10
)

st.sidebar.markdown("---")
st.sidebar.subheader("🗺️ 参数稳健性")
run_robust = st.sidebar.checkbox("运行参数稳健性矩阵", value=True)

run_btn = st.sidebar.button("运行完整回测")

if fast_window >= slow_window:
    st.sidebar.error("短期均线必须小于长期均线！")
    st.stop()

if rolling_train_days <= rolling_test_days:
    st.sidebar.error("训练窗口必须大于测试窗口！")
    st.stop()

@st.cache_data(show_spinner="正在获取行情数据...")
def load_data(asset_type, symbol, start_date, end_date):
    s = start_date.strftime("%Y%m%d")
    e = end_date.strftime("%Y%m%d")

    if asset_type == "ETF":
        csv_path = os.path.join(os.path.dirname(__file__), "510300_sina.csv")
        df = pd.read_csv(csv_path)
        df["date"] = pd.to_datetime(df["date"])

        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        df = df.dropna(subset=["date", "open", "high", "low", "close"])
        df = df[
            (df["date"] >= pd.to_datetime(start_date))
            & (df["date"] <= pd.to_datetime(end_date) + pd.Timedelta(days=1))
        ]
        df = df.sort_values("date").reset_index(drop=True)

    else:
        df = ak.stock_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date=s,
            end_date=e,
            adjust="qfq"
        )

    rename_map = {
        "日期": "date",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume"
    }
    df = df.rename(columns=rename_map)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    for col in ["open", "close", "high", "low", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df[["date", "open", "close", "high", "low", "volume"]].dropna()

def run_backtest(
    df,
    fast_window,
    slow_window,
    initial_cash,
    commission_rate
):
    df = df.copy()

    df["fast_ma"] = df["close"].rolling(fast_window).mean()
    df["slow_ma"] = df["close"].rolling(slow_window).mean()

    df["signal"] = 0

    df.loc[
        (df["fast_ma"] > df["slow_ma"])
        & (df["fast_ma"].shift(1) <= df["slow_ma"].shift(1)),
        "signal"
    ] = 1

    df.loc[
        (df["fast_ma"] < df["slow_ma"])
        & (df["fast_ma"].shift(1) >= df["slow_ma"].shift(1)),
        "signal"
    ] = -1

    cash = float(initial_cash)
    position = 0.0
    equity_curve = []
    trades = []
    pending_order = None

    for i, row in df.iterrows():
        if pending_order is not None:
            price = row["open"]

            if pending_order == "buy" and position == 0:
                max_shares = int(
                    cash / (price * (1 + commission_rate)) // 100 * 100
                )

                if max_shares > 0:
                    cost = max_shares * price
                    fee = cost * commission_rate
                    cash -= (cost + fee)
                    position = max_shares

                    trades.append({
                        "日期": row["date"],
                        "方向": "买入",
                        "价格": round(price, 4),
                        "数量": max_shares,
                        "手续费": round(fee, 2)
                    })

            elif pending_order == "sell" and position > 0:
                proceeds = position * price
                fee = proceeds * commission_rate
                cash += (proceeds - fee)

                trades.append({
                    "日期": row["date"],
                    "方向": "卖出",
                    "价格": round(price, 4),
                    "数量": int(position),
                    "手续费": round(fee, 2)
                })

                position = 0.0

            pending_order = None

        if row["signal"] == 1 and position == 0:
            pending_order = "buy"
        elif row["signal"] == -1 and position > 0:
            pending_order = "sell"

        total_asset = cash + position * row["close"]

        equity_curve.append({
            "date": row["date"],
            "equity": total_asset
        })

    equity = pd.DataFrame(equity_curve)
    trades_df = pd.DataFrame(trades)
    equity["daily_return"] = equity["equity"].pct_change()

    total_return = equity["equity"].iloc[-1] / initial_cash - 1
    days = len(equity)
    years = days / 252 if days > 0 else np.nan

    annual_return = (
        (1 + total_return) ** (1 / years) - 1
        if years > 0 else np.nan
    )

    rf = 0.0
    excess = equity["daily_return"].dropna() - rf / 252

    sharpe = (
        np.sqrt(252) * excess.mean() / excess.std()
        if excess.std() > 0 else np.nan
    )

    cummax = equity["equity"].cummax()
    drawdown = equity["equity"] / cummax - 1
    max_drawdown = drawdown.min()

    win = 0
    total_closed = 0
    pnl_list = []

    if not trades_df.empty:
        buy_price = None
        buy_qty = 0

        for _, t in trades_df.iterrows():
            if t["方向"] == "买入":
                buy_price = t["价格"]
                buy_qty = t["数量"]

            elif t["方向"] == "卖出" and buy_price is not None:
                total_closed += 1

                sell_amount = t["价格"] * t["数量"]
                buy_amount = buy_price * buy_qty
                pnl = sell_amount - buy_amount
                pnl_list.append(pnl)

                if pnl > 0:
                    win += 1

                buy_price = None
                buy_qty = 0

    win_rate = win / total_closed if total_closed > 0 else np.nan

    avg_win = (
        np.mean([p for p in pnl_list if p > 0])
        if any(p > 0 for p in pnl_list) else np.nan
    )

    avg_loss = (
        np.mean([abs(p) for p in pnl_list if p < 0])
        if any(p < 0 for p in pnl_list) else np.nan
    )

    profit_loss_ratio = (
        avg_win / avg_loss
        if avg_loss is not None
        and not np.isnan(avg_loss)
        and avg_loss > 0
        else np.nan
    )

    calmar = (
        annual_return / abs(max_drawdown)
        if not np.isnan(annual_return) and max_drawdown < 0
        else np.nan
    )

    first = df.iloc[0]
    bench_price = first["open"]

    bench_max_shares = int(
        initial_cash / (bench_price * (1 + commission_rate)) // 100 * 100
    )

    bench_cost = bench_max_shares * bench_price
    bench_fee = bench_cost * commission_rate
    bench_cash_left = initial_cash - bench_cost - bench_fee
    bench_final = (
        bench_cash_left
        + bench_max_shares * df.iloc[-1]["close"]
    )

    bench_total_return = bench_final / initial_cash - 1
    bench_annual_return = (
        (1 + bench_total_return) ** (1 / years) - 1
        if years > 0 else np.nan
    )

    metrics = {
        "期末总资产": round(equity["equity"].iloc[-1], 2),
        "累计收益率": total_return,
        "年化收益率": annual_return,
        "夏普比率": sharpe,
        "最大回撤": max_drawdown,
        "卡玛比率": calmar,
        "盈亏比": profit_loss_ratio,
        "完成交易笔数": total_closed,
        "胜率": win_rate,
        "买入持有期末": round(bench_final, 2),
        "买入持有收益率": bench_total_return
    }

    return df, equity, trades_df, metrics

def parse_param_list(text):
    try:
        return [int(x.strip()) for x in text.split(",") if x.strip()]
    except Exception:
        return []

def safe_metric(value, kind="num", digits=3):
    if value is None:
        return "NA"
    if isinstance(value, float) and np.isnan(value):
        return "NA"

    if kind == "pct":
        return f"{value * 100:.2f}%"
    if kind == "money":
        return f"{value:,.2f}"
    return round(value, digits)

def rolling_walk_forward(
    raw,
    fast_list,
    slow_list,
    train_days,
    test_days,
    step_days,
    initial_cash,
    commission_rate
):
    records = []
    n = len(raw)

    start = 0
    fold_id = 1

    while start + train_days + test_days <= n:
        train_df = raw.iloc[start:start + train_days].copy()
        test_df = raw.iloc[
            start + train_days:
            start + train_days + test_days
        ].copy()

        best = None

        for f in fast_list:
            for s in slow_list:
                if f >= s:
                    continue

                try:
                    _, _, _, m = run_backtest(
                        train_df,
                        f,
                        s,
                        initial_cash,
                        commission_rate
                    )

                    score = m["夏普比率"]
                    if np.isnan(score):
                        score = -999

                    candidate = {
                        "fast": f,
                        "slow": s,
                        "train_sharpe": m["夏普比率"],
                        "train_calmar": m["卡玛比率"],
                        "train_maxdd": m["最大回撤"],
                        "train_annual": m["年化收益率"]
                    }

                    if best is None or score > best["score"]:
                        best = {
                            "score": score,
                            **candidate
                        }

                except Exception:
                    continue

        if best is None:
            start += step_days
            fold_id += 1
            continue

        try:
            _, eq_test, tr_test, m_test = run_backtest(
                test_df,
                best["fast"],
                best["slow"],
                initial_cash,
                commission_rate
            )

            records.append({
                "折数": fold_id,
                "训练开始": train_df["date"].iloc[0],
                "训练结束": train_df["date"].iloc[-1],
                "测试开始": test_df["date"].iloc[0],
                "测试结束": test_df["date"].iloc[-1],
                "最优短期": best["fast"],
                "最优长期": best["slow"],
                "训练夏普": best["train_sharpe"],
                "测试累计收益": m_test["累计收益率"],
                "测试年化": m_test["年化收益率"],
                "测试夏普": m_test["夏普比率"],
                "测试卡玛": m_test["卡玛比率"],
                "测试最大回撤": m_test["最大回撤"],
                "测试盈亏比": m_test["盈亏比"],
                "测试胜率": m_test["胜率"],
                "测试交易": m_test["完成交易笔数"]
            })

        except Exception:
            pass

        start += step_days
        fold_id += 1

    return pd.DataFrame(records)

if run_btn:
    try:
        with st.spinner("正在加载数据并执行完整专业回测..."):
            raw = load_data(
                asset_type,
                symbol.strip(),
                start_date,
                end_date
            )

            if len(raw) < slow_window + 5:
                st.error("有效数据太少，请拉长时间区间！")
                st.stop()

            df, equity, trades_df, metrics = run_backtest(
                raw,
                fast_window,
                slow_window,
                float(initial_cash),
                float(commission_rate)
            )

        st.success("✅ 完整回测完成")

        st.subheader("核心绩效指标")

        r1 = st.columns(3)
        r1[0].metric("期末总资产", safe_metric(metrics["期末总资产"], "money"))
        r1[1].metric("累计收益率", safe_metric(metrics["累计收益率"], "pct"))
        r1[2].metric("年化收益率", safe_metric(metrics["年化收益率"], "pct"))

        r2 = st.columns(4)
        r2[0].metric("夏普比率", safe_metric(metrics["夏普比率"]))
        r2[1].metric("最大回撤", safe_metric(metrics["最大回撤"], "pct"))
        r2[2].metric("卡玛比率", safe_metric(metrics["卡玛比率"]))
        r2[3].metric("盈亏比", safe_metric(metrics["盈亏比"]))

        r3 = st.columns(4)
        r3[0].metric("完成交易", metrics["完成交易笔数"])
        r3[1].metric("胜率", safe_metric(metrics["胜率"], "pct"))
        r3[2].metric("买入持有期末", safe_metric(metrics["买入持有期末"], "money"))
        r3[3].metric("买入持有收益率", safe_metric(metrics["买入持有收益率"], "pct"))

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=equity["date"],
            y=equity["equity"],
            mode="lines",
            name="双均线策略"
        ))

        first_open = df.iloc[0]["open"]
        bench_shares = int(
            initial_cash
            / (first_open * (1 + commission_rate))
            // 100 * 100
        )
        b_cost = bench_shares * first_open
        b_fee = b_cost * commission_rate
        b_left = initial_cash - b_cost - b_fee

        bench_equity = [
            b_left + bench_shares * r["close"]
            for _, r in df.iterrows()
        ]

        fig.add_trace(go.Scatter(
            x=df["date"],
            y=bench_equity,
            mode="lines",
            name="买入持有"
        ))

        fig.update_layout(
            title="总资产对比：双均线 vs 买入持有",
            xaxis_title="日期",
            yaxis_title="总资产（元）",
            height=450
        )

        st.plotly_chart(fig, use_container_width=True)

        fig2 = go.Figure()

        fig2.add_trace(go.Scatter(
            x=df["date"],
            y=df["close"],
            mode="lines",
            name="收盘价"
        ))
        fig2.add_trace(go.Scatter(
            x=df["date"],
            y=df["fast_ma"],
            mode="lines",
            name=f"{fast_window}日均线"
        ))
        fig2.add_trace(go.Scatter(
            x=df["date"],
            y=df["slow_ma"],
            mode="lines",
            name=f"{slow_window}日均线"
        ))

        if not trades_df.empty:
            buys = trades_df[trades_df["方向"] == "买入"]
            sells = trades_df[trades_df["方向"] == "卖出"]

            fig2.add_trace(go.Scatter(
                x=buys["日期"],
                y=buys["价格"],
                mode="markers",
                marker=dict(symbol="triangle-up", size=12, color="red"),
                name="买入"
            ))

            fig2.add_trace(go.Scatter(
                x=sells["日期"],
                y=sells["价格"],
                mode="markers",
                marker=dict(symbol="triangle-down", size=12, color="green"),
                name="卖出"
            ))

        fig2.update_layout(
            title="价格、双均线与交易点",
            xaxis_title="日期",
            yaxis_title="价格",
            height=450
        )

        st.plotly_chart(fig2, use_container_width=True)

        fast_list = parse_param_list(compare_fasts)
        slow_list = parse_param_list(compare_slows)

        if run_compare:
            st.subheader("📊 参数网格对比")

            compare_rows = []

            for f in fast_list:
                for s in slow_list:
                    if f >= s:
                        continue

                    try:
                        _, _, _, m = run_backtest(
                            raw,
                            f,
                            s,
                            float(initial_cash),
                            float(commission_rate)
                        )

                        compare_rows.append({
                            "短期": f,
                            "长期": s,
                            "累计收益率": safe_metric(m["累计收益率"], "pct"),
                            "年化收益率": safe_metric(m["年化收益率"], "pct"),
                            "夏普": safe_metric(m["夏普比率"]),
                            "卡玛": safe_metric(m["卡玛比率"]),
                            "最大回撤": safe_metric(m["最大回撤"], "pct"),
                            "盈亏比": safe_metric(m["盈亏比"]),
                            "胜率": safe_metric(m["胜率"], "pct"),
                            "交易": m["完成交易笔数"]
                        })

                    except Exception:
                        continue

            if compare_rows:
                compare_df = pd.DataFrame(compare_rows)
                st.dataframe(compare_df, use_container_width=True)

                st.caption(
                    "评价顺序：夏普、卡玛、最大回撤、盈亏比；"
                    "禁止只按历史最高累计收益挑参数。"
                )
            else:
                st.info("没有可用参数组合。")

        if run_split:
            st.subheader("🧪 前后分段验证")

            mid_idx = len(raw) // 2
            first_half = raw.iloc[:mid_idx].copy()
            second_half = raw.iloc[mid_idx:].copy()

            if (
                len(first_half) < slow_window + 5
                or len(second_half) < slow_window + 5
            ):
                st.warning("分段后数据不足。")
            else:
                _, _, _, m1 = run_backtest(
                    first_half,
                    fast_window,
                    slow_window,
                    float(initial_cash),
                    float(commission_rate)
                )

                _, _, _, m2 = run_backtest(
                    second_half,
                    fast_window,
                    slow_window,
                    float(initial_cash),
                    float(commission_rate)
                )

                split_df = pd.DataFrame([
                    {
                        "区间": "前段",
                        "期末": safe_metric(m1["期末总资产"], "money"),
                        "累计": safe_metric(m1["累计收益率"], "pct"),
                        "年化": safe_metric(m1["年化收益率"], "pct"),
                        "夏普": safe_metric(m1["夏普比率"]),
                        "卡玛": safe_metric(m1["卡玛比率"]),
                        "最大回撤": safe_metric(m1["最大回撤"], "pct"),
                        "交易": m1["完成交易笔数"]
                    },
                    {
                        "区间": "后段",
                        "期末": safe_metric(m2["期末总资产"], "money"),
                        "累计": safe_metric(m2["累计收益率"], "pct"),
                        "年化": safe_metric(m2["年化收益率"], "pct"),
                        "夏普": safe_metric(m2["夏普比率"]),
                        "卡玛": safe_metric(m2["卡玛比率"]),
                        "最大回撤": safe_metric(m2["最大回撤"], "pct"),
                        "交易": m2["完成交易笔数"]
                    }
                ])

                st.dataframe(split_df, use_container_width=True)

        if run_rolling:
            st.subheader("🔁 多区间滚动 Walk-forward 验证")

            with st.spinner("正在执行滚动样本外验证..."):
                rolling_df = rolling_walk_forward(
                    raw,
                    fast_list,
                    slow_list,
                    int(rolling_train_days),
                    int(rolling_test_days),
                    int(rolling_step_days),
                    float(initial_cash),
                    float(commission_rate)
                )

            if rolling_df.empty:
                st.warning(
                    "当前数据长度不足以完成滚动验证，请增加日期范围或降低训练/测试窗口。"
                )
            else:
                st.dataframe(
                    rolling_df.style.format({
                        "训练夏普": "{:.3f}",
                        "测试累计收益": "{:.2%}",
                        "测试年化": "{:.2%}",
                        "测试夏普": "{:.3f}",
                        "测试卡玛": "{:.3f}",
                        "测试最大回撤": "{:.2%}",
                        "测试盈亏比": "{:.3f}",
                        "测试胜率": "{:.2%}"
                    }),
                    use_container_width=True
                )

                valid_sharpe = rolling_df["测试夏普"].replace(
                    [np.inf, -np.inf], np.nan
                ).dropna()

                valid_calmar = rolling_df["测试卡玛"].replace(
                    [np.inf, -np.inf], np.nan
                ).dropna()

                positive_folds = (rolling_df["测试累计收益"] > 0).sum()

                summary = pd.DataFrame([{
                    "折数": len(rolling_df),
                    "平均测试夏普": valid_sharpe.mean() if len(valid_sharpe) else np.nan,
                    "夏普标准差": valid_sharpe.std() if len(valid_sharpe) else np.nan,
                    "最差测试夏普": valid_sharpe.min() if len(valid_sharpe) else np.nan,
                    "平均测试卡玛": valid_calmar.mean() if len(valid_calmar) else np.nan,
                    "正收益折数": positive_folds,
                    "正收益比例": positive_folds / len(rolling_df)
                }])

                st.subheader("滚动样本外汇总")
                st.dataframe(summary, use_container_width=True)

                fig3 = go.Figure()
                fig3.add_trace(go.Bar(
                    x=rolling_df["折数"],
                    y=rolling_df["测试夏普"],
                    name="测试夏普"
                ))
                fig3.add_hline(
                    y=0,
                    line_color="black",
                    line_width=1
                )
                fig3.update_layout(
                    title="各折样本外测试夏普",
                    xaxis_title="折数",
                    yaxis_title="夏普",
                    height=400
                )
                st.plotly_chart(fig3, use_container_width=True)

                fig4 = go.Figure()
                fig4.add_trace(go.Bar(
                    x=rolling_df["折数"],
                    y=rolling_df["测试最大回撤"] * 100,
                    name="测试最大回撤"
                ))
                fig4.update_layout(
                    title="各折样本外最大回撤",
                    xaxis_title="折数",
                    yaxis_title="最大回撤（%）",
                    height=400
                )
                st.plotly_chart(fig4, use_container_width=True)

                st.caption(
                    "专业判断：不是某一折特别高就有效；"
                    "要看样本外夏普是否稳定、正收益折占比、最差折和回撤。"
                )

        if run_robust:
            st.subheader("🗺️ 参数稳健性矩阵")

            robust_rows = []

            for f in fast_list:
                for s in slow_list:
                    if f >= s:
                        continue

                    try:
                        _, _, _, m = run_backtest(
                            raw,
                            f,
                            s,
                            float(initial_cash),
                            float(commission_rate)
                        )

                        robust_rows.append({
                            "短期": f,
                            "长期": s,
                            "全样本夏普": m["夏普比率"],
                            "全样本卡玛": m["卡玛比率"],
                            "全样本最大回撤": m["最大回撤"]
                        })

                    except Exception:
                        continue

            if robust_rows:
                robust_df = pd.DataFrame(robust_rows)

                sharpe_pivot = robust_df.pivot(
                    index="短期",
                    columns="长期",
                    values="全样本夏普"
                )

                calmar_pivot = robust_df.pivot(
                    index="短期",
                    columns="长期",
                    values="全样本卡玛"
                )

                fig5 = go.Figure(
                    data=go.Heatmap(
                        z=sharpe_pivot.values,
                        x=sharpe_pivot.columns,
                        y=sharpe_pivot.index,
                        colorscale="RdYlGn",
                        text=np.round(sharpe_pivot.values, 3),
                        texttemplate="%{text}"
                    )
                )
                fig5.update_layout(
                    title="参数稳健性：全样本夏普热力图",
                    xaxis_title="长期均线",
                    yaxis_title="短期均线",
                    height=450
                )
                st.plotly_chart(fig5, use_container_width=True)

                fig6 = go.Figure(
                    data=go.Heatmap(
                        z=calmar_pivot.values,
                        x=calmar_pivot.columns,
                        y=calmar_pivot.index,
                        colorscale="RdYlGn",
                        text=np.round(calmar_pivot.values, 3),
                        texttemplate="%{text}"
                    )
                )
                fig6.update_layout(
                    title="参数稳健性：全样本卡玛热力图",
                    xaxis_title="长期均线",
                    yaxis_title="短期均线",
                    height=450
                )
                st.plotly_chart(fig6, use_container_width=True)

                st.caption(
                    "热力图用途：检查是不是只有 5/20 这一个点好看；"
                    "周围一大片参数都稳定，才叫参数不脆弱。"
                )

        st.subheader("📋 交易明细")

        if trades_df.empty:
            st.info("本区间没有触发完整交易。")
        else:
            st.dataframe(trades_df, use_container_width=True)

        with st.expander("查看行情数据"):
            st.dataframe(df.tail(20), use_container_width=True)

    except Exception as e:
        st.error(f"运行出错：{e}")

else:
    st.info(
        "👉 设置参数后点击「运行完整回测」。"
        "默认：510300，5/20 双均线，含滚动 Walk-forward 与稳健性分析。"
    )