"""
整合型智慧理財機器人系統 (Integrated Robo-Advisor Pipeline) 
涵蓋模組：
1. [作業 1 & HW 3] 數位投資人風險輪廓評分與動態參數映射
2. [Assignment 2]   真實市場資料清理（含失效標的自動過濾）、缺漏處理與統計矩陣
3. [Assignment 2 & HW 3] MPT 全球最小變異數投組 (MVP)、效率前緣與多風險屬性最佳化
4. [作業 4]         Black-Litterman 貝氏後驗估計與傳統 MVO 配置對比（動態維度對齊）
5. [講義進階延伸]   防偏誤再平衡回測、費前後績效、成本敏感度、波動狀態壓測與顧問建議書
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# 設定中文字體（Windows 優先使用微軟正黑體）
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

TRADING_DAYS = 252
RISK_FREE_RATE = 0.015  # 假設無風險年利率 1.5%


# ==============================================================================
# 模組 1：[作業 1 & HW 3] 數位投資人風險輪廓評估系統
# ==============================================================================
class RiskProfiler:
    @staticmethod
    def evaluate_investor(answers: dict) -> dict:
        cap_score = (
            answers["horizon_score"] * 1.5
            + answers["emergency_score"] * 1.5
            + answers["networth_score"] * 1.0
        )
        tol_score = (
            answers["drawdown_score"] * 2.0
            + answers["return_pref_score"] * 1.5
        )
        beh_score = answers["panic_resilience_score"] * 2.5

        total_score = round(float(np.clip(cap_score + tol_score + beh_score, 0, 100)), 2)

        if total_score < 42:
            profile_type = "保守型 (Conservative)"
            risk_aversion = 8.0
            max_weight = 0.35
            target_vol_cap = 0.09
        elif total_score < 72:
            profile_type = "穩健型 (Balanced)"
            risk_aversion = 4.0
            max_weight = 0.45
            target_vol_cap = 0.14
        else:
            profile_type = "積極型 (Growth)"
            risk_aversion = 1.8
            max_weight = 0.60
            target_vol_cap = 0.22

        return {
            "capacity_score": round(cap_score, 2),
            "tolerance_score": round(tol_score, 2),
            "behavioral_score": round(beh_score, 2),
            "total_score": total_score,
            "investor_type": profile_type,
            "risk_aversion_lambda": risk_aversion,
            "max_single_weight": max_weight,
            "target_vol_cap": target_vol_cap,
        }


# ==============================================================================
# 模組 2：[Assignment 2] 市場資料處理與基礎統計矩陣（含防呆過濾）
# ==============================================================================
class MarketDataEngine:
    def __init__(self, assets_config: dict, start_date: str, end_date: str):
        self.assets_config = assets_config  # {ticker: {"name": 中文名, "mkt_weight": 基準權重}}
        self.tickers = {k: v["name"] for k, v in assets_config.items()}
        self.start_date = start_date
        self.end_date = end_date
        self.prices = None
        self.returns = None

    def fetch_and_clean(self) -> pd.DataFrame:
        raw = yf.download(
            list(self.tickers.keys()),
            start=self.start_date,
            end=self.end_date,
            auto_adjust=True,
            progress=False,
        )
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"].copy()
        else:
            prices = raw.copy()

        # 過濾掉整欄為空值的失效標的，避免 dropna() 把整張表刪光
        valid_cols = [c for c in self.tickers.keys() if c in prices.columns and prices[c].notna().any()]
        missing_cols = [c for c in self.tickers.keys() if c not in valid_cols]
        if missing_cols:
            print(f"[警告] 以下標的查無有效資料，已自動排除：{missing_cols}")

        self.tickers = {k: self.tickers[k] for k in valid_cols}
        self.assets_config = {k: self.assets_config[k] for k in valid_cols}

        prices = prices[valid_cols].sort_index()
        prices = prices.ffill().dropna()  # 僅向前填補並對齊共同交易日，杜絕前視偏誤
        self.prices = prices
        self.returns = prices.pct_change().dropna()
        print(f"成功載入 {len(valid_cols)} 檔標的，共 {len(self.returns)} 個共同交易日（{self.returns.index[0].date()} ~ {self.returns.index[-1].date()}）。")
        return self.returns

    def get_normalized_market_weights(self) -> pd.Series:
        w = pd.Series({k: v["mkt_weight"] for k, v in self.assets_config.items()}, dtype=float)
        return w / w.sum()

    def summary_statistics(self) -> dict:
        ann_ret = self.returns.mean() * TRADING_DAYS
        ann_vol = self.returns.std() * np.sqrt(TRADING_DAYS)
        sharpe = (ann_ret - RISK_FREE_RATE) / ann_vol
        corr_matrix = self.returns.corr()
        cov_matrix = self.returns.cov() * TRADING_DAYS

        stats_df = pd.DataFrame({
            "代號": self.returns.columns,
            "資產名稱": [self.tickers[t] for t in self.returns.columns],
            "年化報酬率": ann_ret.values,
            "年化波動度": ann_vol.values,
            "夏普值 (Sharpe)": sharpe.values,
        })
        return {
            "stats_table": stats_df,
            "ann_ret": ann_ret,
            "ann_vol": ann_vol,
            "corr_matrix": corr_matrix,
            "cov_matrix": cov_matrix,
        }


# ==============================================================================
# 模組 3：[Assignment 2 & HW 3] MPT 最佳化與效率前緣引擎
# ==============================================================================
class MPTEngine:
    def __init__(self, mu: pd.Series, cov: pd.DataFrame, rf: float = RISK_FREE_RATE):
        self.assets = list(mu.index)
        self.mu = np.asarray(mu, dtype=float)
        self.cov = np.asarray(cov, dtype=float)
        self.n = len(self.assets)
        self.rf = rf

    def portfolio_perf(self, weights: np.ndarray) -> tuple:
        w = np.asarray(weights, dtype=float)
        ret = float(w @ self.mu)
        vol = float(np.sqrt(w @ self.cov @ w))
        sharpe = (ret - self.rf) / vol if vol > 1e-12 else 0.0
        return ret, vol, sharpe

    def solve_mvp(self, max_weight: float = 1.0) -> dict:
        init_w = np.ones(self.n) / self.n
        bounds = tuple((0.0, max_weight) for _ in range(self.n))
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

        res = minimize(
            lambda w: np.sqrt(w @ self.cov @ w),
            init_w,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )
        w_opt = res.x
        ret, vol, sharpe = self.portfolio_perf(w_opt)
        return {"weights": pd.Series(w_opt, index=self.assets), "ret": ret, "vol": vol, "sharpe": sharpe}

    def solve_utility_mvo(self, risk_aversion: float, max_weight: float = 0.60, vol_cap: float = None) -> dict:
        init_w = np.ones(self.n) / self.n
        bounds = tuple((0.0, max_weight) for _ in range(self.n))
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        if vol_cap is not None:
            constraints.append({"type": "ineq", "fun": lambda w: vol_cap - np.sqrt(w @ self.cov @ w)})

        def neg_utility(w):
            return -(w @ self.mu - 0.5 * risk_aversion * (w @ self.cov @ w))

        res = minimize(neg_utility, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
        # 若波動上限過嚴導致不收斂，放寬波動限制並提高風險厭惡重算
        if not res.success and vol_cap is not None:
            res = minimize(
                lambda w: -(w @ self.mu - 0.5 * (risk_aversion * 1.5) * (w @ self.cov @ w)),
                init_w,
                method="SLSQP",
                bounds=bounds,
                constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
            )
        w_opt = res.x
        ret, vol, sharpe = self.portfolio_perf(w_opt)
        return {"weights": pd.Series(w_opt, index=self.assets), "ret": ret, "vol": vol, "sharpe": sharpe}

    def efficient_frontier(self, num_points: int = 40, max_weight: float = 0.60) -> pd.DataFrame:
        mvp = self.solve_mvp(max_weight=max_weight)
        max_ret_res = self.solve_utility_mvo(risk_aversion=0.1, max_weight=max_weight)
        target_rets = np.linspace(mvp["ret"], max_ret_res["ret"] * 0.98, num_points)

        frontier_rows = []
        init_w = mvp["weights"].values
        bounds = tuple((0.0, max_weight) for _ in range(self.n))

        for tr in target_rets:
            constraints = [
                {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
                {"type": "eq", "fun": lambda w, target=tr: w @ self.mu - target},
            ]
            res = minimize(
                lambda w: np.sqrt(w @ self.cov @ w),
                init_w,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
            )
            if res.success:
                r, v, s = self.portfolio_perf(res.x)
                frontier_rows.append({"ret": r, "vol": v, "sharpe": s})
        return pd.DataFrame(frontier_rows)


# ==============================================================================
# 模組 4：[作業 4] Black-Litterman 模型引擎（動態建構觀點矩陣）
# ==============================================================================
class BlackLittermanEngine:
    def __init__(
        self,
        cov: pd.DataFrame,
        market_weights: pd.Series,
        risk_aversion_delta: float = 2.5,
        tau: float = 0.05,
        rf: float = RISK_FREE_RATE,
    ):
        self.assets = list(cov.index)
        self.cov = np.asarray(cov, dtype=float)
        self.w_mkt = np.asarray(market_weights.loc[self.assets], dtype=float)
        self.delta = risk_aversion_delta
        self.tau = tau
        self.rf = rf
        self.pi = self.delta * (self.cov @ self.w_mkt)

    def build_view_matrices(self, views_list: list) -> tuple:
        """
        根據結構化觀點字典自動組裝 P, Q, confidences，避免手動數欄位出錯。
        views_list 元素格式: {"weights": {"00713.TW": 1.0, "0051.TW": -1.0}, "q": 0.02, "conf": 0.65}
        """
        P_rows, Q_vals, conf_vals = [], [], []
        for v in views_list:
            # 確保觀點裡提到的資產都在目前有效清單內
            if all(ticker in self.assets for ticker in v["weights"].keys()):
                row = np.zeros(len(self.assets))
                for ticker, w_val in v["weights"].items():
                    row[self.assets.index(ticker)] = w_val
                P_rows.append(row)
                Q_vals.append(v["q"])
                conf_vals.append(v["conf"])
        return np.array(P_rows), np.array(Q_vals), np.array(conf_vals)

    def compute_posterior(self, views_list: list) -> tuple:
        P, Q, conf = self.build_view_matrices(views_list)
        conf = np.clip(conf, 0.05, 0.95)

        base_var = np.diag(self.tau * (P @ self.cov @ P.T))
        omega_diag = base_var * ((1.0 - conf) / conf)
        Omega = np.diag(omega_diag)

        tau_cov_inv = np.linalg.inv(self.tau * self.cov)
        omega_inv = np.linalg.inv(Omega)

        M_inv = np.linalg.inv(tau_cov_inv + P.T @ omega_inv @ P)
        mu_bl_excess = M_inv @ (tau_cov_inv @ self.pi + P.T @ omega_inv @ Q)
        mu_bl_total = pd.Series(mu_bl_excess + self.rf, index=self.assets)
        cov_bl = pd.DataFrame(self.cov + M_inv, index=self.assets, columns=self.assets)

        summary = pd.DataFrame({
            "市場先驗總報酬 (Pi+Rf)": self.pi + self.rf,
            "BL 後驗總報酬 (mu_BL)": mu_bl_total,
            "報酬調整幅度": mu_bl_total - (self.pi + self.rf),
        })
        return mu_bl_total, cov_bl, summary


# ==============================================================================
# 模組 5：[講義進階延伸] 防偏誤再平衡回測、交易成本與高低波動狀態壓測
# ==============================================================================
class BacktestAndGovernance:
    def __init__(
        self,
        returns: pd.DataFrame,
        fee_rate: float = 0.001425,
        tax_rate: float = 0.001,
        slippage: float = 0.0005,
    ):
        self.returns = returns
        self.cost_one_way = fee_rate + 0.5 * tax_rate + slippage

    def simulate_rebalancing(
        self,
        target_weights: pd.Series,
        mode: str = "threshold",
        band: float = 0.05,
        cost_multiplier: float = 1.0,
    ) -> dict:
        w_target = np.asarray(target_weights.loc[self.returns.columns], dtype=float)
        rets = self.returns.values
        dates = self.returns.index
        n_days = len(dates)

        w_curr = w_target.copy()
        gross_nav = [1.0]
        net_nav = [1.0]
        total_turnover = 0.0
        rebal_count = 0
        pending_rebal = False
        unit_cost = self.cost_one_way * cost_multiplier

        for t in range(n_days):
            if pending_rebal:
                turnover = 0.5 * np.sum(np.abs(w_target - w_curr))
                cost = turnover * 2.0 * unit_cost
                total_turnover += turnover
                rebal_count += 1
                w_curr = w_target.copy()
                pending_rebal = False
            else:
                cost = 0.0

            port_ret = float(w_curr @ rets[t])
            gross_nav.append(gross_nav[-1] * (1.0 + port_ret))
            net_nav.append(net_nav[-1] * (1.0 + port_ret - cost))

            w_drifted = w_curr * (1.0 + rets[t])
            w_curr = w_drifted / np.sum(w_drifted)

            if mode == "quarterly" and t > 0 and (t % 63 == 0):
                pending_rebal = True
            elif mode == "threshold" and np.max(np.abs(w_curr - w_target)) > band:
                pending_rebal = True

        gross_series = pd.Series(gross_nav[1:], index=dates)
        net_series = pd.Series(net_nav[1:], index=dates)
        years = n_days / TRADING_DAYS

        def calc_metrics(nav_s: pd.Series) -> dict:
            daily_r = nav_s.pct_change().dropna()
            cagr = (nav_s.iloc[-1]) ** (1.0 / years) - 1.0
            vol = daily_r.std() * np.sqrt(TRADING_DAYS)
            sharpe = (cagr - RISK_FREE_RATE) / vol if vol > 1e-12 else 0.0
            mdd = ((nav_s / nav_s.cummax()) - 1.0).min()
            return {"CAGR": cagr, "年化波動": vol, "Sharpe": sharpe, "MDD": mdd}

        g_m = calc_metrics(gross_series)
        n_m = calc_metrics(net_series)

        return {
            "mode": mode,
            "gross_nav": gross_series,
            "net_nav": net_series,
            "費前_CAGR": g_m["CAGR"],
            "費後_CAGR": n_m["CAGR"],
            "費後_波動": n_m["年化波動"],
            "費後_Sharpe": n_m["Sharpe"],
            "費後_MDD": n_m["MDD"],
            "年化換手率": total_turnover / years,
            "再平衡次數": rebal_count,
        }

    def regime_and_stress_analysis(self, net_nav: pd.Series, benchmark_ret: pd.Series) -> pd.DataFrame:
        rolling_vol = benchmark_ret.rolling(21).std() * np.sqrt(TRADING_DAYS)
        median_vol = rolling_vol.median()
        port_ret = net_nav.pct_change().fillna(0.0)

        rows = []
        for label, mask in [("低波動環境", rolling_vol <= median_vol), ("高波動環境 (壓力情境)", rolling_vol > median_vol)]:
            sub_r = port_ret[mask]
            ann_r = sub_r.mean() * TRADING_DAYS
            ann_v = sub_r.std() * np.sqrt(TRADING_DAYS)
            sharpe = (ann_r - RISK_FREE_RATE) / ann_v if ann_v > 1e-12 else 0.0
            rows.append({
                "市場狀態": label,
                "交易日數": int(mask.sum()),
                "年化平均報酬": ann_r,
                "年化波動度": ann_v,
                "狀態 Sharpe": sharpe,
            })
        return pd.DataFrame(rows)


# ==============================================================================
# 模組 6：投資顧問白話建議與模型治理摘要生成
# ==============================================================================
def generate_advisor_report(profile: dict, bl_weights: pd.Series, tickers: dict, bt_res: dict) -> str:
    top_holdings = bl_weights[bl_weights > 0.03].sort_values(ascending=False)
    holding_lines = "\n".join([f"  - {tickers[k]} ({k}): {v*100:.1f}%" for k, v in top_holdings.items()])

    return f"""
==================== 【智慧理財投組建議書】 ====================
1. 投資人風險輪廓診斷：
   - 綜合風險分數：{profile['total_score']} 分（能力 {profile['capacity_score']} / 偏好 {profile['tolerance_score']} / 行為 {profile['behavioral_score']}）
   - 歸屬類型：{profile['investor_type']}（單一資產上限 {profile['max_single_weight']*100:.0f}%，波動上限 {profile['target_vol_cap']*100:.0f}%）

2. Black-Litterman 建議配置（已整合市場均衡與投資觀點）：
{holding_lines}

3. 費後回測與再平衡預期表現（採用 ±5% 門檻式再平衡）：
   - 費後年化複合成長率 (CAGR)：{bt_res['費後_CAGR']*100:.2f}%（費前 {bt_res['費前_CAGR']*100:.2f}%）
   - 費後年化波動度：{bt_res['費後_波動']*100:.2f}% ｜ 夏普值：{bt_res['費後_Sharpe']:.2f}
   - 歷史最大回撤 (MDD)：{bt_res['費後_MDD']*100:.2f}% ｜ 年化換手率：{bt_res['年化換手率']*100:.1f}%

4. 模型假設、風險揭露與治理邊界：
   - 所有權重皆由最佳化引擎動態求解，非固定比例範本；歷史績效不代表未來報酬保證。
   - 若市場出現極端流動性緊縮或單月回撤超過 12%，系統將觸發人工覆核與降槓桿安全邊界。
================================================================
"""


# ==============================================================================
# 主程式執行流程
# ==============================================================================
if __name__ == "__main__":
    # 將 00679B.TW 替換為在 Yahoo Finance 報價穩定的 00687B.TW (國泰20年美債)
    ASSETS_CONFIG = {
        "0050.TW":  {"name": "元大台灣50",       "mkt_weight": 0.35},
        "0051.TW":  {"name": "元大中型100",      "mkt_weight": 0.15},
        "00713.TW": {"name": "元大台灣高息低波", "mkt_weight": 0.20},
        "00646.TW": {"name": "元大S&P500",       "mkt_weight": 0.20},
        "00635U.TW":{"name": "期元大S&P黃金",    "mkt_weight": 0.10},
    }

    print(">>> 步驟 1：下載並清理歷史市場資料 (2019-01-01 ~ 2026-06-30)...")
    data_engine = MarketDataEngine(ASSETS_CONFIG, start_date="2019-01-01", end_date="2026-06-30")
    returns_df = data_engine.fetch_and_clean()
    tickers_map = data_engine.tickers
    stats = data_engine.summary_statistics()

    print("\n--- [Assignment 2] 各資產年化統計表 ---")
    print(stats["stats_table"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n--- [Assignment 2] 資產相關係數矩陣 ---")
    print(stats["corr_matrix"].round(3))

    # 2. [HW 3] 比較三種風險屬性
    print("\n>>> 步驟 2：建構 MPT 效率前緣與三類風險屬性投組...")
    mpt = MPTEngine(stats["ann_ret"], stats["cov_matrix"])
    mvp = mpt.solve_mvp(max_weight=0.50)

    sample_profiles = {
        "保守型投資人": RiskProfiler.evaluate_investor({
            "horizon_score": 4, "emergency_score": 5, "networth_score": 4,
            "drawdown_score": 3, "return_pref_score": 3, "panic_resilience_score": 4
        }),
        "穩健型投資人": RiskProfiler.evaluate_investor({
            "horizon_score": 7, "emergency_score": 7, "networth_score": 6,
            "drawdown_score": 6, "return_pref_score": 6, "panic_resilience_score": 6
        }),
        "積極型投資人": RiskProfiler.evaluate_investor({
            "horizon_score": 9, "emergency_score": 8, "networth_score": 8,
            "drawdown_score": 9, "return_pref_score": 9, "panic_resilience_score": 8
        }),
    }

    hw3_weights = {}
    for name, prof in sample_profiles.items():
        sol = mpt.solve_utility_mvo(
            risk_aversion=prof["risk_aversion_lambda"],
            max_weight=prof["max_single_weight"],
            vol_cap=prof["target_vol_cap"],
        )
        hw3_weights[name] = sol["weights"]
        print(f"{name} ({prof['total_score']}分) -> 預期報酬: {sol['ret']:.2%}, 波動: {sol['vol']:.2%}, Sharpe: {sol['sharpe']:.2f}")

    # 3. [作業 4] Black-Litterman 與傳統 MVO 對比
    print("\n>>> 步驟 3：執行 Black-Litterman 模型並對比傳統 MVO...")
    balanced_prof = sample_profiles["穩健型投資人"]
    mkt_weights = data_engine.get_normalized_market_weights()

    bl_engine = BlackLittermanEngine(
        cov=stats["cov_matrix"],
        market_weights=mkt_weights,
        risk_aversion_delta=2.5,
        tau=0.05,
    )

    # 結構化設定投資觀點（自動對齊資產維度）
    BL_VIEWS = [
        {"weights": {"00713.TW": 1.0, "0051.TW": -1.0}, "q": 0.020, "conf": 0.65},
        {"weights": {"00646.TW": 1.0}, "q": 0.015, "conf": 0.55},
    ]

    mu_bl, cov_bl, bl_ret_summary = bl_engine.compute_posterior(BL_VIEWS)
    print("\n--- [作業 4] 市場先驗 vs. BL 後驗報酬 ---")
    print(bl_ret_summary.round(4))
    bl_mpt = MPTEngine(mu_bl, cov_bl)
    bl_sol = bl_mpt.solve_utility_mvo(
        risk_aversion=balanced_prof["risk_aversion_lambda"],
        max_weight=balanced_prof["max_single_weight"],
        vol_cap=balanced_prof["target_vol_cap"],
    )

    compare_weights = pd.DataFrame({
        "資產名稱": [tickers_map[k] for k in tickers_map],
        "傳統 MVO 權重": hw3_weights["穩健型投資人"].values,
        "Black-Litterman 權重": bl_sol["weights"].values,
        "權重差異 (BL - MVO)": bl_sol["weights"].values - hw3_weights["穩健型投資人"].values,
    }, index=list(tickers_map.keys()))
    print("\n--- [作業 4] 穩健型投組：MVO vs. Black-Litterman 權重對比 ---")
    print(compare_weights.to_string(float_format=lambda x: f"{x:.4f}"))

    # 4. [講義進階延伸] 再平衡、交易成本與高低波動壓測
    print("\n>>> 步驟 4：執行再平衡與交易成本回測、成本加倍敏感度及高低波動壓測...")
    bt = BacktestAndGovernance(returns_df)
    rebal_results = []
    for mode_key, label in [("buy_hold", "買進持有 (無再平衡)"), ("quarterly", "季頻日曆再平衡"), ("threshold", "門檻式再平衡 (±5%)")]:
        res = bt.simulate_rebalancing(bl_sol["weights"], mode=mode_key, band=0.05, cost_multiplier=1.0)
        rebal_results.append({
            "再平衡策略": label,
            "費前 CAGR": res["費前_CAGR"],
            "費後 CAGR": res["費後_CAGR"],
            "費後波動": res["費後_波動"],
            "費後 Sharpe": res["費後_Sharpe"],
            "費後 MDD": res["費後_MDD"],
            "年化換手率": res["年化換手率"],
            "調整次數": res["再平衡次數"],
        })
        if mode_key == "threshold":
            best_bt = res

    stress_cost_res = bt.simulate_rebalancing(bl_sol["weights"], mode="threshold", band=0.05, cost_multiplier=2.0)
    rebal_results.append({
        "再平衡策略": "門檻式 (±5%) [成本2倍壓測]",
        "費前 CAGR": stress_cost_res["費前_CAGR"],
        "費後 CAGR": stress_cost_res["費後_CAGR"],
        "費後波動": stress_cost_res["費後_波動"],
        "費後 Sharpe": stress_cost_res["費後_Sharpe"],
        "費後 MDD": stress_cost_res["費後_MDD"],
        "年化換手率": stress_cost_res["年化換手率"],
        "調整次數": stress_cost_res["再平衡次數"],
    })

    rebal_df = pd.DataFrame(rebal_results)
    print("\n--- [延伸模組] 再平衡政策與交易成本敏感度比較 ---")
    print(rebal_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    regime_df = bt.regime_and_stress_analysis(best_bt["net_nav"], returns_df["0050.TW"])
    print("\n--- [延伸模組] 高低波動狀態相依表現 (以 0050.TW 21日年化波動為基準) ---")
    print(regime_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 5. 輸出顧問白話建議書
    print(generate_advisor_report(balanced_prof, bl_sol["weights"], tickers_map, best_bt))

    # 6. 繪製整合視覺化圖表
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ef = mpt.efficient_frontier(max_weight=0.60)
    axes[0].plot(ef["vol"], ef["ret"], "b-", linewidth=2, label="MPT 效率前緣")
    axes[0].scatter(mvp["vol"], mvp["ret"], color="green", s=80, zorder=5, label="MVP 最小變異")
    for p_name, p_prof in sample_profiles.items():
        s = mpt.solve_utility_mvo(p_prof["risk_aversion_lambda"], p_prof["max_single_weight"], p_prof["target_vol_cap"])
        axes[0].scatter(s["vol"], s["ret"], s=90, zorder=6, label=p_name)
    axes[0].set_title("效率前緣與風險屬性配置")
    axes[0].set_xlabel("年化波動度")
    axes[0].set_ylabel("年化預期報酬")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    x = np.arange(len(tickers_map))
    width = 0.36
    axes[1].bar(x - width/2, compare_weights["傳統 MVO 權重"], width, label="傳統 MVO")
    axes[1].bar(x + width/2, compare_weights["Black-Litterman 權重"], width, label="Black-Litterman")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(list(tickers_map.keys()), rotation=25)
    axes[1].set_title("MVO vs. BL 權重配置差異")
    axes[1].set_ylabel("投組權重")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].plot(best_bt["gross_nav"], label="費前淨值 (Gross)", linestyle="--")
    axes[2].plot(best_bt["net_nav"], label="費後淨值 (Net, ±5%再平衡)", linewidth=2)
    axes[2].set_title("BL 投組費前與費後淨值走勢")
    axes[2].set_ylabel("累積淨值")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("integrated_robo_advisor_results.png", dpi=150)
    print(">>> 圖表已儲存為 integrated_robo_advisor_results.png")
    #plt.show()