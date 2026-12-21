"""
智慧理財機器人互動系統 (Streamlit Frontend)
架構設計：
- 匯入 engine.py 的核心量化引擎（支援 @st.cache_data 快取加速）
- 採多頁籤 (Tabs) 模組化設計，方便後續直接新增新分頁或新模型
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import yfinance as yf
from pathlib import Path
from matplotlib import font_manager
import matplotlib.pyplot as plt

FONT_PATH = Path(__file__).resolve().parent / "NotoSansTC-VariableFont_wght.ttf"
zh_font = font_manager.FontProperties(fname=str(FONT_PATH)) if FONT_PATH.exists() else None

BASE_KNOWN_NAMES = {
    "0050.TW": "元大台灣50",
    "0051.TW": "元大中型100",
    "00713.TW": "元大台灣高息低波",
    "00646.TW": "元大S&P500",
    "00635U.TW": "期元大S&P黃金",
    "2330.TW": "台積電",
    "2332.TW": "友達光電",
    "2454.TW": "聯發科",
    "SPY": "SPDR 標普500 ETF",
    "QQQ": "Invesco 納斯達克100 ETF",
    "GLD": "SPDR 黃金 ETF",
    "IEF": "iShares 7-10年期美債 ETF",
}

@st.cache_data(ttl=86400, show_spinner=False)
def resolve_asset_names(tickers: tuple[str, ...]) -> dict[str, str]:
    names = {}
    for tk in tickers:
        if tk in BASE_KNOWN_NAMES:
            names[tk] = BASE_KNOWN_NAMES[tk]
            continue
        fetched = ""
        try:
            info = yf.Ticker(tk).info or {}
            fetched = (info.get("longName") or info.get("shortName") or "").strip()
        except Exception:
            fetched = ""
        names[tk] = fetched if fetched else tk
    return names

# 匯入你原本已經跑通的核心引擎（請將 1.py 改名為 engine.py）
from engine import (
    RiskProfiler,
    MarketDataEngine,
    MPTEngine,
    BlackLittermanEngine,
    BacktestAndGovernance,
    generate_advisor_report,
    TRADING_DAYS,
    RISK_FREE_RATE,
)

# ==============================================================================
# 頁面基本設定
# ==============================================================================
st.set_page_config(
    page_title="理財機器人 | Robo-Advisor",
    page_icon="",
    layout="wide",
)

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

st.title("量化資產配置平台")
st.caption("整合風險輪廓評估、MPT 效率前緣、Black-Litterman 貝氏觀點、再平衡交易成本與壓力測試")


# ==============================================================================
# 快取資料抓取（避免每次拉動滑桿都重新向 Yahoo Finance 下載）
# ==============================================================================
import json

@st.cache_data(ttl=3600, show_spinner="正在從 Yahoo Finance 下載並對齊歷史行情...")
def load_market_data(assets_json: str, start_dt: str, end_dt: str):
    assets_dict = json.loads(assets_json)
    engine = MarketDataEngine(assets_dict, start_date=start_dt, end_date=end_dt)
    returns = engine.fetch_and_clean()
    stats = engine.summary_statistics()
    mkt_w = engine.get_normalized_market_weights()
    return returns, stats, mkt_w, engine.tickers



# ==============================================================================
# 側邊欄：投資人問卷、資金規模與模型參數設定
# ==============================================================================
with st.sidebar:
    st.header("1. 簡單 3 題，了解你的理財風格")

    horizon_choice = st.selectbox(
        "這筆錢打算放多久？",
        ["1 年內（隨時可能用到）", "1～3 年（中期目標）", "3～7 年（穩健累積）", "7 年以上（長期退休／資產成長）"],
        index=2,
    )
    emergency_choice = st.selectbox(
        "目前手邊的緊急預備金夠嗎？",
        ["尚未準備（不到 1 個月生活費）", "約 1～3 個月生活費", "約 3～6 個月生活費", "6 個月以上，生活開銷很穩健"],
        index=2,
    )
    networth_choice = st.selectbox(
        "這筆投資占你可運用資金的比例？",
        ["幾乎全部資金（比例偏高）", "一半以上", "約 2～5 成", "占很小一部分（閒錢投資）"],
        index=2,
    )
    drawdown_choice = st.selectbox(
        "如果帳戶帳面一度下跌，你比較能接受哪一種？",
        ["最多跌約 5% 就會睡不好", "能接受約 10% 上下的起伏", "能接受約 20% 左右的波動", "只要長期向上，短期 25% 以上也能扛"],
        index=1,
    )
    ret_choice = st.selectbox(
        "你對報酬與穩定的期待比較偏向？",
        ["盡量求穩、少起伏最重要", "穩穩賺、不要大起大落", "追求比定存／通膨高一些的成長", "積極追求較高長期報酬"],
        index=2,
    )
    panic_choice = st.selectbox(
        "股市大跌 20% 時，你通常會怎麼做？",
        ["很想趕快賣出止血", "先放著不動，不太敢加碼", "冷靜檢視後，可能小額分批買進", "視為逢低布局機會，照計畫執行"],
        index=1,
    )

    # 將白話選項轉換為 RiskProfiler 所需的 1~10 分數
    horizon_map = {
        "1 年內（隨時可能用到）": 2,
        "1～3 年（中期目標）": 4,
        "3～7 年（穩健累積）": 7,
        "7 年以上（長期退休／資產成長）": 9,
    }
    emergency_map = {
        "尚未準備（不到 1 個月生活費）": 2,
        "約 1～3 個月生活費": 4,
        "約 3～6 個月生活費": 7,
        "6 個月以上，生活開銷很穩健": 9,
    }
    networth_map = {
        "幾乎全部資金（比例偏高）": 3,
        "一半以上": 5,
        "約 2～5 成": 7,
        "占很小一部分（閒錢投資）": 9,
    }
    drawdown_map = {
        "最多跌約 5% 就會睡不好": 2,
        "能接受約 10% 上下的起伏": 5,
        "能接受約 20% 左右的波動": 7,
        "只要長期向上，短期 25% 以上也能扛": 9,
    }
    ret_map = {
        "盡量求穩、少起伏最重要": 2,
        "穩穩賺、不要大起大落": 5,
        "追求比定存／通膨高一些的成長": 7,
        "積極追求較高長期報酬": 9,
    }
    panic_map = {
        "很想趕快賣出止血": 2,
        "先放著不動，不太敢加碼": 5,
        "冷靜檢視後，可能小額分批買進": 8,
        "視為逢低布局機會，照計畫執行": 9,
    }

    horizon = horizon_map[horizon_choice]
    emergency = emergency_map[emergency_choice]
    networth = networth_map[networth_choice]
    drawdown = drawdown_map[drawdown_choice]
    ret_pref = ret_map[ret_choice]
    panic = panic_map[panic_choice]

    st.divider()
    st.header("2. 你的投資金額與調整習慣")
    initial_capital = st.number_input("一開始打算投入多少錢？（元）", min_value=10000, value=500000, step=50000)
    monthly_dca = st.number_input("每個月固定存多少進來？（元）", min_value=0, value=10000, step=2000)

    rebal_style = st.selectbox(
        "投資比例跑掉多少時，你希望系統提醒調整？",
        ["較細膩調整（偏離 3%）", "適中平衡（偏離 5%）", "省事少交易（偏離 10%）"],
        index=1,
    )
    rebal_band = {"較細膩調整（偏離 3%）": 0.03, "適中平衡（偏離 5%）": 0.05, "省事少交易（偏離 10%）": 0.10}[rebal_style]
    
    st.divider()
    st.header("自訂投資標的（ETF / 股票）")

    preset_choice = st.selectbox(
        "快速套用組合（或選「自訂輸入」）",
        [
            "台美股與黃金核心組（0050.TW, 0051.TW, 00713.TW, 00646.TW, 00635U.TW）",
            "台股龍頭成長組（0050.TW, 2330.TW, 2454.TW, 00713.TW）",
            "美股多元資產組（SPY, QQQ, GLD, IEF）",
            "自訂輸入代號",
        ],
        index=0,
    )

    preset_map = {
        "台美股與黃金核心組（0050.TW, 0051.TW, 00713.TW, 00646.TW, 00635U.TW）": "0050.TW, 0051.TW, 00713.TW, 00646.TW, 00635U.TW",
        "台股龍頭成長組（0050.TW, 2330.TW, 2454.TW, 00713.TW）": "0050.TW, 2330.TW, 2454.TW, 00713.TW",
        "美股多元資產組（SPY, QQQ, GLD, IEF）": "SPY, QQQ, GLD, IEF",
        "自訂輸入代號": "",
    }

    default_raw = preset_map[preset_choice]
    raw_tickers_input = st.text_input(
        "輸入股票或 ETF 代號（以逗號分隔，台股加 .TW）",
        value=default_raw if default_raw else "0050.TW, 2330.TW, 00646.TW",
        help="例如：0050.TW, 2330.TW, 00878.TW 或 SPY, GLD",
    )

    # 清理輸入：支援全形逗號與頓號、轉大寫、去空白、保序去重
    cleaned_str = raw_tickers_input.replace("，", ",").replace("、", ",")
    parsed_tickers = []
    for t in cleaned_str.split(","):
        tk = t.strip().upper()
        if tk and tk not in parsed_tickers:
            parsed_tickers.append(tk)

    if len(parsed_tickers) < 2:
        st.warning("請至少輸入 2 個有效代號（以逗號分隔）才能進行投組最佳化與相關性分析。")
        st.stop()

    # 動態建立 active_assets_config，讓後續引擎直接吃相同結構
    base_known_names = {
        "0050.TW": "元大台灣50",
        "0051.TW": "元大中型100",
        "00713.TW": "元大台灣高息低波",
        "00646.TW": "元大S&P500",
        "00635U.TW": "期元大S&P黃金",
        "2330.TW": "台積電",
        "2454.TW": "聯發科",
    }
    
    resolved_names = resolve_asset_names(tuple(parsed_tickers))
    eq_w = 1.0 / len(parsed_tickers)
    active_assets_config = {
    tk: {"name": resolved_names.get(tk, tk), "mkt_weight": eq_w}
    for tk in parsed_tickers
}
    st.divider()
    st.header("3. 你對市場的直覺看法")
    view1_stance = st.selectbox(
        "高股息／低波動 ETF（00713）相較中型股（0051）的表現看法？",
        ["看淡（-2%）", "中性（0%）", "適度看好（+2%）", "較看好（+4%）"],
        index=2,
    )
    view1_conf_label = st.select_slider("這個看法的把握度", options=["低", "中", "高"], value="中")

    view2_stance = st.selectbox(
        "美股 S&P 500 ETF（00646）未來表現看法？",
        ["保守看待（0%）", "溫和看好（+1.5%）", "明顯看好（+3.5%）"],
        index=1,
    )
    view2_conf_label = st.select_slider("對美股看法的把握度", options=["低", "中", "高"], value="中")

    q1_val = {"看淡（-2%）": -0.02, "中性（0%）": 0.0, "適度看好（+2%）": 0.02, "較看好（+4%）": 0.04}[view1_stance]
    q2_val = {"保守看待（0%）": 0.0, "溫和看好（+1.5%）": 0.015, "明顯看好（+3.5%）": 0.035}[view2_stance]
    conf_map = {"低": 0.35, "中": 0.60, "高": 0.80}
    conf1_val = conf_map[view1_conf_label]
    conf2_val = conf_map[view2_conf_label]

    with st.expander("進階回測與模型參數（選填）", expanded=False):
        start_date = st.date_input("歷史回測起始日", pd.to_datetime("2019-01-01")).strftime("%Y-%m-%d")
        end_date = st.date_input("歷史回測結束日", pd.to_datetime("2026-06-30")).strftime("%Y-%m-%d")
        cost_mult = st.select_slider("交易手續費／稅負壓力倍率", options=[0.5, 1.0, 1.5, 2.0, 5.0], value=1.0)
        tau_val = st.slider("市場先驗權重縮放 (tau)", 0.01, 0.20, 0.05, step=0.01)
if start_date >= end_date:
    st.warning("回測起始日必須早於結束日，請調整側邊欄「進階回測與模型參數」的日期區間。")
    st.stop()
# ==============================================================================
# 核心運算管線執行
# ==============================================================================


# 1. 評估投資人
profile = RiskProfiler.evaluate_investor({
    "horizon_score": horizon,
    "emergency_score": emergency,
    "networth_score": networth,
    "drawdown_score": drawdown,
    "return_pref_score": ret_pref,
    "panic_resilience_score": panic,
})

# 2. 載入市場資料
returns_df, stats, mkt_weights, tickers_map = load_market_data(
    json.dumps(active_assets_config, ensure_ascii=False), start_date, end_date
)
if returns_df is None or returns_df.empty or returns_df.shape[1] < 2:
    st.error("目前選取的區間或標的沒有足夠的歷史交易資料（至少需 2 檔），請檢查代號或調整回測日期後再試一次。")
    st.stop()

# 3. 執行傳統 MVO 與效率前緣
mpt = MPTEngine(stats["ann_ret"], stats["cov_matrix"])
mvp = mpt.solve_mvp(max_weight=0.50)
mvo_sol = mpt.solve_utility_mvo(
    risk_aversion=profile["risk_aversion_lambda"],
    max_weight=profile["max_single_weight"],
    vol_cap=profile["target_vol_cap"],
)

# 4. 執行 Black-Litterman
bl_engine = BlackLittermanEngine(
    cov=stats["cov_matrix"],
    market_weights=mkt_weights,
    risk_aversion_delta=2.5,
    tau=tau_val,
)
BL_VIEWS = [
    {"weights": {"00713.TW": 1.0, "0051.TW": -1.0}, "q": q1_val, "conf": conf1_val},
    {"weights": {"00646.TW": 1.0}, "q": q2_val, "conf": conf2_val},
]

# 動態對齊 Black-Litterman 觀點（避免自訂標的時缺代號報錯）
available_cols = list(returns_df.columns)
dynamic_bl_views = []

if "00713.TW" in available_cols and "0051.TW" in available_cols:
    dynamic_bl_views.append({"weights": {"00713.TW": 1.0, "0051.TW": -1.0}, "q": q1_val, "conf": conf1_val})
elif len(available_cols) >= 2:
    dynamic_bl_views.append({"weights": {available_cols[0]: 1.0, available_cols[1]: -1.0}, "q": q1_val, "conf": conf1_val})

if "00646.TW" in available_cols:
    dynamic_bl_views.append({"weights": {"00646.TW": 1.0}, "q": q2_val, "conf": conf2_val})
elif len(available_cols) >= 1:
    dynamic_bl_views.append({"weights": {available_cols[-1]: 1.0}, "q": q2_val, "conf": conf2_val})

# 接著呼叫原本的 compute_posterior，把原本的 BL_VIEWS 換成 dynamic_bl_views


cols = list(returns_df.columns)
dynamic_bl_views = [
    {"weights": {cols[0]: 1.0, cols[1]: -1.0}, "q": q1_val, "conf": conf1_val},
    {"weights": {cols[-1]: 1.0}, "q": q2_val, "conf": conf2_val},
]
mu_bl, cov_bl, bl_ret_summary = bl_engine.compute_posterior(dynamic_bl_views)

bl_mpt = MPTEngine(mu_bl, cov_bl)
bl_sol = bl_mpt.solve_utility_mvo(
    risk_aversion=profile["risk_aversion_lambda"],
    max_weight=profile["max_single_weight"],
    vol_cap=profile["target_vol_cap"],
)

# 5. 回測與壓力測試
bt = BacktestAndGovernance(returns_df)
bt_threshold = bt.simulate_rebalancing(bl_sol["weights"], mode="threshold", band=rebal_band, cost_multiplier=cost_mult)
bt_quarterly = bt.simulate_rebalancing(bl_sol["weights"], mode="quarterly", band=rebal_band, cost_multiplier=cost_mult)
bt_buyhold = bt.simulate_rebalancing(bl_sol["weights"], mode="buy_hold", band=rebal_band, cost_multiplier=cost_mult)
bench_col = (
    "0050.TW" if "0050.TW" in returns_df.columns
    else ("SPY" if "SPY" in returns_df.columns else returns_df.columns[0])
)
regime_df = bt.regime_and_stress_analysis(bt_threshold["net_nav"], returns_df[bench_col])

# ==============================================================================
# 頂部 KPI 摘要看板
# ==============================================================================
k1, k2, k3, k4 = st.columns(4)
k1.metric("風險輪廓評分", f"{profile['total_score']} 分", profile["investor_type"])
k2.metric("BL 預期年化報酬", f"{bl_sol['ret']*100:.2f}%", f"波動上限 {profile['target_vol_cap']*100:.0f}%")
k3.metric("回測費後 CAGR", f"{bt_threshold['費後_CAGR']*100:.2f}%", f"Sharpe {bt_threshold['費後_Sharpe']:.2f}")
k4.metric("歷史最大回撤 (MDD)", f"{bt_threshold['費後_MDD']*100:.2f}%", f"年化換手 {bt_threshold['年化換手率']*100:.1f}%")


# ==============================================================================
# 主功能分頁區（未來要擴充新功能，直接在此新增 Tab 即可）
# ==============================================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "風險診斷與建議書",
    "市場統計與相關性",
    "MPT 效率前緣",
    "BL vs. MVO 配置對比",
    "再平衡與壓力測試",
    "資金配置與未來推演 (延伸)",
])

# --- Tab 1: 風險診斷與建議書 ---
with tab1:
    col_a, col_b = st.columns([1, 1.4])
    with col_a:
        st.subheader("三維度風險評分拆解")
        score_df = pd.DataFrame({
            "維度": ["財務能力", "風險偏好", "行為穩定度"],
            "得分": [profile["capacity_score"], profile["tolerance_score"], profile["behavioral_score"]],
        })
        st.bar_chart(
        score_df.set_index("維度")["得分"],
        height=240,
        horizontal=True,
        use_container_width=True,
    )
    st.dataframe(score_df, hide_index=True, use_container_width=True)


        
    with col_b:
        base_report = generate_advisor_report(profile, bl_sol["weights"], tickers_map, bt_threshold)
        drawdown_cap_map = {
    "最多跌約 5% 就會睡不好": 0.05,
    "能接受約 10% 上下的起伏": 0.10,
    "能接受約 20% 左右的波動": 0.20,
    "只要長期向上，短期 25% 以上也能扛": 0.25,
}
user_mdd_cap = drawdown_cap_map.get(drawdown_choice, 0.20)
actual_mdd = abs(float(bt_threshold["費後_MDD"]))
est_max_loss_amt = (initial_capital + monthly_dca * 12) * actual_mdd

if actual_mdd <= user_mdd_cap:
    mdd_status = (
        f"回測最大回撤 {actual_mdd*100:.1f}% 在你可接受的 {user_mdd_cap*100:.0f}% 範圍內"
        f"（仍有 {(user_mdd_cap - actual_mdd)*100:.1f}% 緩衝空間）。"
    )
else:
    mdd_status = (
        f"回測最大回撤 {actual_mdd*100:.1f}% 已超過你設定的 {user_mdd_cap*100:.0f}% 承受上限"
        f"（超出 {(actual_mdd - user_mdd_cap)*100:.1f}%），建議降低股票比重或調高防禦資產。"
    )

action_guide = (
    f"\n【給你的白話行動重點】\n"
    f"- 建倉與扣款：先依建議比例投入初始資金 {initial_capital:,.0f} 元，"
    f"之後每月固定投入 {monthly_dca:,.0f} 元。\n"
    f"- 何時調整：任一資產比例偏離目標超過 ±{rebal_band*100:.0f}% 再調整，"
    f"不需頻繁進出。\n"
    f"- 回撤試算：{mdd_status}\n"
    f"  若以第一年累計投入約 {initial_capital + monthly_dca*12:,.0f} 元估算，"
    f"遇 {actual_mdd*100:.1f}% 回撤帳面最大約 {est_max_loss_amt:,.0f} 元，"
    f"務必使用閒錢投資。"
)
st.code(base_report + action_guide, language="text")

import io
import pandas as pd

full_report_text = base_report + action_guide

weights_rows = [
        {
            "代號": tk,
            "資產名稱": active_assets_config.get(tk, {}).get("name", tk),
            "BL建議權重": round(float(w), 4),
            "初始投入金額": round(float(initial_capital) * float(w), 0),
            "每月定期定額": round(float(monthly_dca) * float(w), 0),
        }
        for tk, w in bl_sol["weights"].items()
    ]
weights_df = pd.DataFrame(weights_rows)

csv_buf = io.StringIO()
weights_df.to_csv(csv_buf, index=False)
csv_bytes = ("\ufeff" + csv_buf.getvalue()).encode("utf-8")

dl_col1, dl_col2 = st.columns(2)
with dl_col1:
        st.download_button(
            label="下載建議書 (.txt)",
            data=full_report_text.encode("utf-8-sig"),
            file_name=f"robo_advisor_report_{end_date}.txt",
            mime="text/plain; charset=utf-8",
            width="stretch",
        )
with dl_col2:
        st.download_button(
            label="下載配置明細 (.csv)",
            data=csv_bytes,
            file_name=f"robo_advisor_weights_{end_date}.csv",
            mime="text/csv; charset=utf-8",
            width="stretch",
        )

# --- Tab 2: Assignment 2 市場資料與相關性 ---
with tab2:
    st.subheader("資產年化報酬、波動度與夏普值")
    st.dataframe(
        stats["stats_table"].style.format({
            "年化報酬率": "{:.2%}",
            "年化波動度": "{:.2%}",
            "夏普值 (Sharpe)": "{:.2f}",
        }),
        use_container_width=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("日報酬相關係數矩陣")
        st.dataframe(stats["corr_matrix"].style.background_gradient(cmap="Blues").format("{:.3f}"), use_container_width=True)
    with c2:
        st.subheader("年化共變異數矩陣")
        st.dataframe(stats["cov_matrix"].style.format("{:.4f}"), use_container_width=True)

# --- Tab 3: HW 3 效率前緣 ---
with tab3:
    st.subheader("MPT 效率前緣與風險屬性落點")
    ef_df = mpt.efficient_frontier(max_weight=0.60)
    plot_df = pd.DataFrame({
            "年化波動度": list(ef_df["vol"]) + [mvp["vol"], mvo_sol["vol"]],
            "年化預期報酬": list(ef_df["ret"]) + [mvp["ret"], mvo_sol["ret"]],
            "類別": (
                ["MPT 效率前緣"] * len(ef_df)
                + ["MVP 全球最小變異", f"當前投資人 ({profile['investor_type']})"]
            ),
        })
    import altair as alt
    ef_chart_df = ef_df.rename(columns={"vol": "年化波動度", "ret": "年化預期報酬"}).copy()

    ef_layer = (
        alt.Chart(ef_chart_df)
        .mark_line(color="#1f77b4", strokeWidth=3)
        .encode(
            x=alt.X("年化波動度:Q", scale=alt.Scale(zero=False), title="年化波動度"),
            y=alt.Y("年化預期報酬:Q", scale=alt.Scale(zero=False), title="年化預期報酬"),
        )
    )
    
    mvp_layer = (
        alt.Chart(pd.DataFrame([{"x": float(mvp["vol"]), "y": float(mvp["ret"])}]))
        .mark_point(filled=True, color="#2ca02c", size=220)
        .encode(x="x:Q", y="y:Q")
    )
    
    cur_layer = (
        alt.Chart(pd.DataFrame([{"x": float(mvo_sol["vol"]), "y": float(mvo_sol["ret"])}]))
        .mark_point(filled=True, color="#d62728", size=260)
        .encode(x="x:Q", y="y:Q", tooltip=["x:Q", "y:Q"])
    )
    
    st.altair_chart((ef_layer + mvp_layer + cur_layer).properties(height=380), use_container_width=True)
    st.caption("圖例：藍線＝MPT 效率前緣｜綠點＝MVP 最小變異｜紅點＝目前配置")

# --- Tab 4: 作業 4 BL vs MVO ---
with tab4:
    st.subheader("市場均衡先驗 vs. Black-Litterman 後驗預期報酬")
    st.dataframe(bl_ret_summary.style.format("{:.2%}"), use_container_width=True)

    st.subheader("傳統 MVO 與 Black-Litterman 最適權重對比")
    comp_df = pd.DataFrame({
        "資產名稱": [tickers_map[k] for k in tickers_map],
        "市場基準權重": mkt_weights.values,
        "傳統 MVO 權重": mvo_sol["weights"].values,
        "Black-Litterman 權重": bl_sol["weights"].values,
        "權重差異 (BL - MVO)": bl_sol["weights"].values - mvo_sol["weights"].values,
    }, index=list(tickers_map.keys()))

    col_t, col_p = st.columns([1.2, 1])
    with col_t:
        st.dataframe(
            comp_df.style.format({
                "市場基準權重": "{:.1%}",
                "傳統 MVO 權重": "{:.1%}",
                "Black-Litterman 權重": "{:.1%}",
                "權重差異 (BL - MVO)": "{:+.1%}",
            }),
            use_container_width=True,
        )
    with col_p:
        import altair as alt

            w_df = (
                comp_df[["傳統 MVO 權重", "Black-Litterman 權重"]]
                .reset_index()
                .rename(columns={"index": "標的"})
                .melt(id_vars="標的", var_name="模型", value_name="權重")
            )
            chart_w = (
                alt.Chart(w_df)
                .mark_bar()
                .encode(
                    x=alt.X("標的:N", axis=alt.Axis(labelAngle=0, title=None)),
                    y=alt.Y("權重:Q", axis=alt.Axis(format=".0%", title="權重")),
                    color=alt.Color("模型:N", legend=alt.Legend(title=None, orient="bottom")),
                    xOffset="模型:N",
                    tooltip=["標的", "模型", alt.Tooltip("權重:Q", format=".1%")],
                )
                .properties(height=340)
            )
            st.altair_chart(chart_w, use_container_width=True)
# --- Tab 5: 再平衡、交易成本與波動壓測 ---
with tab5:
    st.subheader("不同再平衡機制與交易成本績效比較")
    summary_rebal = pd.DataFrame([
        {
            "策略": "買進持有 (無再平衡)",
            "費前 CAGR": bt_buyhold["費前_CAGR"],
            "費後 CAGR": bt_buyhold["費後_CAGR"],
            "費後波動": bt_buyhold["費後_波動"],
            "費後 Sharpe": bt_buyhold["費後_Sharpe"],
            "費後 MDD": bt_buyhold["費後_MDD"],
            "年化換手率": bt_buyhold["年化換手率"],
            "再平衡次數": bt_buyhold["再平衡次數"],
        },
        {
            "策略": "季頻日曆再平衡",
            "費前 CAGR": bt_quarterly["費前_CAGR"],
            "費後 CAGR": bt_quarterly["費後_CAGR"],
            "費後波動": bt_quarterly["費後_波動"],
            "費後 Sharpe": bt_quarterly["費後_Sharpe"],
            "費後 MDD": bt_quarterly["費後_MDD"],
            "年化換手率": bt_quarterly["年化換手率"],
            "再平衡次數": bt_quarterly["再平衡次數"],
        },
        {
            "策略": f"門檻式再平衡 (±{rebal_band*100:.0f}%)",
            "費前 CAGR": bt_threshold["費前_CAGR"],
            "費後 CAGR": bt_threshold["費後_CAGR"],
            "費後波動": bt_threshold["費後_波動"],
            "費後 Sharpe": bt_threshold["費後_Sharpe"],
            "費後 MDD": bt_threshold["費後_MDD"],
            "年化換手率": bt_threshold["年化換手率"],
            "再平衡次數": bt_threshold["再平衡次數"],
        },
    ])
    st.dataframe(
        summary_rebal.style.format({
            "費前 CAGR": "{:.2%}",
            "費後 CAGR": "{:.2%}",
            "費後波動": "{:.2%}",
            "費後 Sharpe": "{:.2f}",
            "費後 MDD": "{:.2%}",
            "年化換手率": "{:.1%}",
        }),
        use_container_width=True,
    )

    nav_chart_df = pd.DataFrame({
        "費前淨值 (Gross)": bt_threshold["gross_nav"],
        "費後淨值 (門檻再平衡Net)": bt_threshold["net_nav"],
        "買進持有 (費後)": bt_buyhold["net_nav"],
    })
    st.line_chart(nav_chart_df)

    st.subheader("高低波動市場狀態相依表現")
    st.dataframe(
        regime_df.style.format({
            "年化平均報酬": "{:.2%}",
            "年化波動度": "{:.2%}",
            "狀態 Sharpe": "{:.2f}",
        }),
        use_container_width=True,
    )

# --- Tab 6: 延伸模組（實際台幣下單金額分配 + 定期定額複利模擬） ---
with tab6:
    st.subheader("實際台幣建倉金額配置表")
    alloc_df = pd.DataFrame({
        "ETF 代號": list(tickers_map.keys()),
        "名稱": [tickers_map[k] for k in tickers_map],
        "BL 建議比例": bl_sol["weights"].values,
        "初始投入金額 (TWD)": np.round(bl_sol["weights"].values * initial_capital, 0),
        "每月定期定額分配 (TWD)": np.round(bl_sol["weights"].values * monthly_dca, 0),
    })
    st.dataframe(
        alloc_df.style.format({
            "BL 建議比例": "{:.1%}",
            "初始投入金額 (TWD)": "{:,.0f}",
            "每月定期定額分配 (TWD)": "{:,.0f}",
        }),
        use_container_width=True,
    )

    st.subheader("未來 10 年資產成長情境推演（樂觀 / 基準 / 壓力）")
    years_proj = 10
    months = np.arange(0, years_proj * 12 + 1)
    r_base = bl_sol["ret"]
    vol_base = bl_sol["vol"]

    def project_wealth(annual_r):
        m_rate = (1 + annual_r) ** (1 / 12) - 1
        vals = [initial_capital]
        for _ in range(1, len(months)):
            vals.append(vals[-1] * (1 + m_rate) + monthly_dca)
        return vals

    proj_df = pd.DataFrame({
        "年數": months / 12,
        "樂觀情境 (+0.5σ)": project_wealth(r_base + 0.5 * vol_base),
        "基準預期 (BL 後驗報酬)": project_wealth(r_base),
        "壓力情境 (-0.5σ)": project_wealth(max(r_base - 0.5 * vol_base, -0.05)),
        "累積投入本金": initial_capital + monthly_dca * months,
    }).set_index("年數")
    st.line_chart(proj_df)
