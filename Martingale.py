"""
Martingale Grid Trading Dashboard — Streamlit
============================================================
SETUP (macOS with Homebrew Python):
  python3 -m venv ~/venv/martingale
  source ~/venv/martingale/bin/activate
  pip install streamlit plotly pandas numpy yfinance
  streamlit run martingale_grid_dashboard.py

SETUP (Windows / Linux):
  python -m venv venv
  venv\\Scripts\\activate      # Windows
  source venv/bin/activate    # Linux
  pip install streamlit plotly pandas numpy yfinance
  streamlit run martingale_grid_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Martingale Grid Trader",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .block-container { padding-top: 1.5rem; }
  .metric-card {
    background: #0e1117;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 14px 18px;
  }
  .stTabs [data-baseweb="tab"] { font-size: 13px; }
  div[data-testid="metric-container"] {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 12px 16px;
  }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR — STOCK PICKER + PARAMETERS
# ─────────────────────────────────────────────
st.sidebar.header("⚙️ Strategy Parameters")

# ── Stock Selection ──────────────────────────
st.sidebar.subheader("📈 Stock Selection")

# Pre-screened candidates (see stock-picking guide below)
CANDIDATES = {
    "AAPL — Apple":           "AAPL",
    "MSFT — Microsoft":       "MSFT",
    "GOOGL — Alphabet":       "GOOGL",
    "NVDA — Nvidia":          "NVDA",
    "JPM — JPMorgan":         "JPM",
    "XOM — ExxonMobil":       "XOM",
    "JNJ — Johnson & Johnson":"JNJ",
    "SPY — S&P 500 ETF":      "SPY",
    "QQQ — Nasdaq ETF":       "QQQ",
    "Custom…":                "CUSTOM",
}

selected_label = st.sidebar.selectbox("Ticker", list(CANDIDATES.keys()), index=7)
ticker_sym = CANDIDATES[selected_label]
if ticker_sym == "CUSTOM":
    ticker_sym = st.sidebar.text_input("Enter ticker", value="TSLA").upper()

lookback_days = st.sidebar.slider("Price history (days)", 60, 365, 180)

# ── Grid Parameters ──────────────────────────
st.sidebar.subheader("🔲 Grid Parameters")
grid_levels   = st.sidebar.slider("Grid levels",        3, 12, 6)
grid_spacing  = st.sidebar.slider("Grid spacing (%)",   0.5, 5.0, 1.5, 0.1)
take_profit   = st.sidebar.slider("Take profit (%)",    1.0, 10.0, 3.0, 0.5)

# ── Martingale Parameters ─────────────────────
st.sidebar.subheader("🔁 Martingale Parameters")
base_lot      = st.sidebar.number_input("Base lot size ($)", 100, 5000, 500, 100)
multiplier    = st.sidebar.slider("Multiplier",          1.1, 3.0, 2.0, 0.1)
account_size  = st.sidebar.number_input("Account size ($)", 5000, 500000, 50000, 1000)
max_drawdown  = st.sidebar.slider("Max drawdown (%)",    5, 50, 20)

st.sidebar.divider()
st.sidebar.caption("⚠️ For educational purposes only. Not financial advice.")


# ─────────────────────────────────────────────
# DATA FETCHING
# ─────────────────────────────────────────────
@st.cache_data(ttl=300)
def fetch_price_data(ticker: str, days: int) -> pd.DataFrame:
    end   = datetime.today()
    start = end - timedelta(days=days)
    df    = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        return pd.DataFrame()
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df = df[["Open","High","Low","Close","Volume"]].dropna()
    return df


@st.cache_data(ttl=300)
def fetch_info(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).info
        return info
    except Exception:
        return {}


# ─────────────────────────────────────────────
# CORE COMPUTATION FUNCTIONS
# ─────────────────────────────────────────────

def compute_grid(entry_price: float, spacing_pct: float, n_levels: int,
                 tp_pct: float, base: float, mult: float) -> pd.DataFrame:
    """
    Build the Martingale grid order table.
    Each level DOWN multiplies position size by `mult`.
    Average entry recalculates cumulatively so TP is always relative
    to your true cost basis.
    """
    rows = []
    cum_lots = 0.0
    cum_cost = 0.0

    for i in range(n_levels):
        price    = entry_price * ((1 - spacing_pct / 100) ** i)
        lot_usd  = base * (mult ** i)          # dollar value of this leg
        shares   = lot_usd / price             # fractional shares
        cum_lots += shares
        cum_cost += lot_usd
        avg_entry = cum_cost / cum_lots
        tp_price  = avg_entry * (1 + tp_pct / 100)
        tp_profit = (tp_price - avg_entry) * cum_lots

        rows.append({
            "Level":        i + 1,
            "Entry Price":  round(price, 4),
            "Lot ($)":      round(lot_usd, 2),
            "Shares":       round(shares, 4),
            "Level Cost":   round(lot_usd, 2),
            "Cum. Cost":    round(cum_cost, 2),
            "Avg Entry":    round(avg_entry, 4),
            "TP Price":     round(tp_price, 4),
            "TP Profit":    round(tp_profit, 2),
        })

    return pd.DataFrame(rows)


def compute_pnl_curve(grid: pd.DataFrame, price_range: np.ndarray) -> np.ndarray:
    """For each price in price_range, compute unrealized P&L if those grid levels fired."""
    pnls = []
    for px in price_range:
        triggered = grid[grid["Entry Price"] >= px]
        if triggered.empty:
            pnls.append(0.0)
        else:
            last = triggered.iloc[-1]
            pnl  = (px - last["Avg Entry"]) * last["Shares"] * len(triggered)
            # recalc properly
            cum_sh = triggered["Shares"].sum()
            avg_e  = triggered["Cum. Cost"].iloc[-1] / cum_sh if cum_sh else 0
            pnls.append((px - avg_e) * cum_sh)
    return np.array(pnls)


def compute_volatility_metrics(df: pd.DataFrame) -> dict:
    """ATR, daily vol, annualized vol, Sharpe proxy."""
    if df.empty or len(df) < 14:
        return {}
    close  = df["Close"].squeeze()
    high   = df["High"].squeeze()
    low    = df["Low"].squeeze()
    ret    = close.pct_change().dropna()

    # ATR (14-period)
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs()
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean().iloc[-1]

    ann_vol  = ret.std() * np.sqrt(252) * 100
    daily_vol= ret.std() * 100
    sharpe   = (ret.mean() / ret.std()) * np.sqrt(252) if ret.std() > 0 else 0

    # RSI-14
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    rsi   = (100 - 100 / (1 + rs)).iloc[-1]

    # 20/50 SMA
    sma20 = close.rolling(20).mean().iloc[-1]
    sma50 = close.rolling(50).mean().iloc[-1] if len(close) >= 50 else None

    return {
        "atr14":    round(float(atr14), 4),
        "ann_vol":  round(float(ann_vol), 2),
        "daily_vol":round(float(daily_vol), 2),
        "sharpe":   round(float(sharpe), 2),
        "rsi":      round(float(rsi), 1),
        "sma20":    round(float(sma20), 4),
        "sma50":    round(float(sma50), 4) if sma50 is not None else None,
        "last":     round(float(close.iloc[-1]), 4),
        "52w_high": round(float(close.tail(252).max()), 4),
        "52w_low":  round(float(close.tail(252).min()), 4),
    }


def auto_suggest_spacing(atr: float, entry: float) -> float:
    """
    Suggest grid spacing as a % of ATR relative to price.
    Rule of thumb: spacing ≈ 0.5–1× ATR as % of price.
    """
    suggested = round((atr / entry) * 100, 2)
    return max(0.5, min(5.0, suggested))


def score_stock_for_grid(metrics: dict, info: dict) -> dict:
    """
    Simple scoring rubric for Martingale-Grid suitability.
    Best candidates: mean-reverting, moderate vol, liquid, range-bound.
    """
    score   = 0
    reasons = []

    vol = metrics.get("ann_vol", 0)
    if 15 <= vol <= 40:
        score += 2; reasons.append("✅ Moderate annualized volatility (15–40%) — ideal for grid")
    elif vol > 40:
        score += 1; reasons.append("⚠️ High volatility (>40%) — wider spacing needed")
    else:
        reasons.append("❌ Low volatility (<15%) — grid profits will be thin")

    rsi = metrics.get("rsi", 50)
    if 40 <= rsi <= 60:
        score += 2; reasons.append("✅ RSI near neutral (40–60) — no strong trend bias")
    elif rsi < 35:
        score += 1; reasons.append("⚠️ RSI oversold (<35) — possible bounce but falling knife risk")
    else:
        reasons.append("⚠️ RSI elevated (>60) — momentum may override mean-reversion")

    mktcap = info.get("marketCap", 0)
    if mktcap > 10e9:
        score += 2; reasons.append("✅ Large-cap (>$10B) — liquid, less gap-risk")
    elif mktcap > 2e9:
        score += 1; reasons.append("⚠️ Mid-cap ($2–10B) — acceptable liquidity")
    else:
        reasons.append("❌ Small-cap (<$2B) — illiquid, gap-down risk is severe")

    beta = info.get("beta", 1.0) or 1.0
    if 0.5 <= beta <= 1.5:
        score += 1; reasons.append("✅ Beta 0.5–1.5 — market-correlated without extremes")
    else:
        reasons.append("⚠️ High beta (>1.5) — amplified moves increase ruin risk")

    sma20 = metrics.get("sma20"); sma50 = metrics.get("sma50"); last = metrics.get("last")
    if sma20 and sma50 and last:
        if sma50 * 0.95 < last < sma50 * 1.05:
            score += 1; reasons.append("✅ Price near 50-SMA — range-bound environment")
        elif last < sma50:
            reasons.append("⚠️ Price below 50-SMA — downtrend; Martingale increases risk")

    grade = "A — Excellent" if score >= 7 else \
            "B — Good"      if score >= 5 else \
            "C — Caution"   if score >= 3 else \
            "D — Avoid"
    return {"score": score, "max": 8, "grade": grade, "reasons": reasons}


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
with st.spinner(f"Fetching {ticker_sym}…"):
    df   = fetch_price_data(ticker_sym, lookback_days)
    info = fetch_info(ticker_sym)

if df.empty:
    st.error(f"Could not fetch data for **{ticker_sym}**. Check the ticker and try again.")
    st.stop()

metrics    = compute_volatility_metrics(df)
entry_px   = metrics["last"]
grid       = compute_grid(entry_px, grid_spacing, grid_levels, take_profit, base_lot, multiplier)
score_data = score_stock_for_grid(metrics, info)
suggested  = auto_suggest_spacing(metrics["atr14"], entry_px)


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
name  = info.get("shortName", ticker_sym)
sec   = info.get("sector", "—")
mc    = info.get("marketCap", 0)
mc_s  = f"${mc/1e9:.1f}B" if mc > 1e9 else f"${mc/1e6:.0f}M" if mc else "—"

st.title(f"📊 Martingale Grid Trader — {name} ({ticker_sym})")
st.caption(f"Sector: {sec}  |  Market Cap: {mc_s}  |  Last: **${entry_px:,.2f}**  |  "
           f"52w Range: ${metrics['52w_low']:,.2f} – ${metrics['52w_high']:,.2f}")


# ─────────────────────────────────────────────
# TOP METRICS ROW
# ─────────────────────────────────────────────
total_cap   = grid["Cum. Cost"].iloc[-1]
total_tp    = grid["TP Profit"].iloc[-1]
max_loss_px = entry_px * (1 - max_drawdown / 100)
last_row    = grid.iloc[-1]
cum_sh_all  = last_row["Shares"] * grid_levels   # approx
max_loss    = (max_loss_px - last_row["Avg Entry"]) * last_row["Shares"] * grid_levels
rr          = abs(total_tp / max_loss) if max_loss != 0 else 0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Entry Price",       f"${entry_px:,.2f}")
c2.metric("Capital Required",  f"${total_cap:,.0f}",
          f"{total_cap/account_size*100:.1f}% of account")
c3.metric("Max TP Profit",     f"+${total_tp:,.0f}",
          f"All {grid_levels} levels → TP")
c4.metric("Ann. Volatility",   f"{metrics['ann_vol']:.1f}%",
          f"ATR-14: ${metrics['atr14']:.2f}")
c5.metric("Grid Score",        score_data["grade"].split("—")[0].strip(),
          score_data["grade"].split("—")[1].strip() if "—" in score_data["grade"] else "")

st.divider()

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Price Chart",
    "🔲 Grid Levels",
    "📊 Visualizer",
    "🎯 Stock Screener",
    "⚠️ Risk Analysis",
])


# ══════════════════════════════════════════════
# TAB 1 — PRICE CHART WITH GRID OVERLAID
# ══════════════════════════════════════════════
with tab1:
    st.subheader("Price Chart with Grid Levels")
    st.caption(f"Suggested grid spacing based on ATR: **{suggested:.1f}%** "
               f"(currently set to {grid_spacing:.1f}%)")

    close = df["Close"].squeeze()
    sma20_s = close.rolling(20).mean()
    sma50_s = close.rolling(50).mean()
    bb_mid  = sma20_s
    bb_std  = close.rolling(20).std()
    bb_up   = bb_mid + 2 * bb_std
    bb_dn   = bb_mid - 2 * bb_std

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.75, 0.25], vertical_spacing=0.04)

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"].squeeze(),
        high=df["High"].squeeze(), low=df["Low"].squeeze(),
        close=close, name="Price",
        increasing_line_color="#26a641", decreasing_line_color="#f85149"
    ), row=1, col=1)

    # Bollinger Bands
    fig.add_trace(go.Scatter(x=df.index, y=bb_up, line=dict(color="rgba(120,120,200,0.4)", width=1),
                             name="BB Upper", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=bb_dn, line=dict(color="rgba(120,120,200,0.4)", width=1),
                             fill="tonexty", fillcolor="rgba(120,120,200,0.05)",
                             name="BB Lower", showlegend=False), row=1, col=1)

    # SMAs
    fig.add_trace(go.Scatter(x=df.index, y=sma20_s, line=dict(color="#f0883e", width=1.2),
                             name="SMA-20"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=sma50_s, line=dict(color="#58a6ff", width=1.2),
                             name="SMA-50"), row=1, col=1)

    # Grid lines
    colors_grid = ["#3fb950", "#56d364", "#7ee787", "#ffa657", "#ff7b72", "#f85149",
                   "#da3633", "#b22222", "#8b0000", "#5a0000", "#3a0000", "#1a0000"]
    for i, row_ in grid.iterrows():
        col_ = colors_grid[min(i, len(colors_grid)-1)]
        fig.add_hline(y=row_["Entry Price"], line_dash="dot",
                      line_color=col_, line_width=1, opacity=0.8,
                      annotation_text=f" L{row_['Level']} ${row_['Entry Price']:.2f}",
                      annotation_position="right", row=1, col=1)

    # Volume
    vol_colors = ["#26a641" if c >= o else "#f85149"
                  for c, o in zip(df["Close"].squeeze(), df["Open"].squeeze())]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"].squeeze(),
                         marker_color=vol_colors, name="Volume", opacity=0.6), row=2, col=1)

    fig.update_layout(
        height=560, template="plotly_dark", paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.02, x=0),
        margin=dict(l=0, r=80, t=30, b=0),
    )
    fig.update_yaxes(gridcolor="#21262d"); fig.update_xaxes(gridcolor="#21262d")
    st.plotly_chart(fig, width='stretch')


# ══════════════════════════════════════════════
# TAB 2 — GRID ORDER TABLE
# ══════════════════════════════════════════════
with tab2:
    st.subheader("Grid Order Table")

    st.info(
        f"**Martingale logic:** Each level DOWN the grid multiplies position size by **{multiplier}×**. "
        f"Average entry price recalculates after each fill, keeping the take-profit target "
        f"at **+{take_profit}%** above the running average."
    )

    display_grid = grid.copy()
    display_grid["% from Entry"] = ((display_grid["Entry Price"] / entry_px - 1) * 100).round(2)
    display_grid["Cap % of Total"] = (display_grid["Level Cost"] / total_cap * 100).round(1)

    def color_rows(row):
        pct = abs(row["% from Entry"])
        if pct < 2:   return ["background-color: #1a2e1a"] * len(row)
        elif pct < 4: return ["background-color: #2e2a1a"] * len(row)
        else:         return ["background-color: #2e1a1a"] * len(row)

    styled = display_grid.style.apply(color_rows, axis=1)\
        .format({
            "Entry Price": "${:.2f}", "Lot ($)": "${:,.0f}",
            "Shares": "{:.3f}", "Level Cost": "${:,.0f}",
            "Cum. Cost": "${:,.0f}", "Avg Entry": "${:.2f}",
            "TP Price": "${:.2f}", "TP Profit": "${:,.0f}",
            "% from Entry": "{:.2f}%", "Cap % of Total": "{:.1f}%"
        })
    st.dataframe(styled, width='stretch', hide_index=True)

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Total Capital Required", f"${total_cap:,.0f}")
    col_b.metric("Total TP Profit (all levels)", f"+${total_tp:,.0f}")
    col_c.metric("Deepest Level Price", f"${grid['Entry Price'].iloc[-1]:.2f}",
                 f"{(grid['Entry Price'].iloc[-1]/entry_px-1)*100:.1f}% from entry")


# ══════════════════════════════════════════════
# TAB 3 — CHARTS
# ══════════════════════════════════════════════
with tab3:
    st.subheader("Strategy Visualizer")

    col_l, col_r = st.columns(2)

    # ── Lot size waterfall ───────────────────
    with col_l:
        st.caption("Position Size per Level ($)")
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=[f"L{r}" for r in grid["Level"]],
            y=grid["Lot ($)"],
            marker_color=colors_grid[:len(grid)],
            name="Lot size ($)",
            text=["$"+f"{v:,.0f}" for v in grid["Lot ($)"]],
            textposition="outside"
        ))
        fig2.add_trace(go.Scatter(
            x=[f"L{r}" for r in grid["Level"]],
            y=grid["Cum. Cost"],
            mode="lines+markers", name="Cum. Cost",
            line=dict(color="#58a6ff", width=2), yaxis="y2"
        ))
        fig2.update_layout(
            height=280, template="plotly_dark", paper_bgcolor="#0e1117",
            plot_bgcolor="#161b22", margin=dict(l=0, r=0, t=10, b=0),
            yaxis2=dict(overlaying="y", side="right", showgrid=False),
            legend=dict(orientation="h", y=-0.15),
        )
        st.plotly_chart(fig2, width='stretch')

    # ── P&L curve ───────────────────────────
    with col_r:
        st.caption("Unrealized P&L vs. Current Price")
        lo = entry_px * (1 - (grid_spacing / 100) * (grid_levels + 2))
        hi = entry_px * 1.06
        px_range = np.linspace(lo, hi, 200)
        pnl_vals = compute_pnl_curve(grid, px_range)

        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=px_range, y=pnl_vals,
            mode="lines", name="P&L",
            line=dict(color="#58a6ff", width=2),
            fill="tozeroy",
            fillcolor="rgba(88,166,255,0.08)"
        ))
        fig3.add_hline(y=0, line_dash="dash", line_color="#f0883e", line_width=1)
        fig3.add_vline(x=entry_px, line_dash="dot", line_color="#3fb950",
                       annotation_text="Entry", line_width=1)
        fig3.update_layout(
            height=280, template="plotly_dark", paper_bgcolor="#0e1117",
            plot_bgcolor="#161b22", margin=dict(l=0, r=0, t=10, b=0),
            xaxis_title="Price ($)", yaxis_title="P&L ($)",
        )
        st.plotly_chart(fig3, width='stretch')

    # ── Capital allocation bar ──────────
    st.caption("Capital Allocation per Level")
    cap_pct = (grid["Level Cost"] / total_cap * 100).round(1)
    fig4 = go.Figure(go.Bar(
        x=[f"Level {i+1}" for i in range(len(grid))],
        y=cap_pct,
        marker_color=colors_grid[:len(grid)],
        text=[f"{v:.1f}%" for v in cap_pct],
        textposition="outside"
    ))
    fig4.update_layout(
        height=260, template="plotly_dark", paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22", margin=dict(l=0, r=0, t=10, b=40),
        yaxis_title="% of Total Capital",
    )
    st.plotly_chart(fig4, width='stretch')

    # ── Martingale multiplier sensitivity ───
    st.caption("Multiplier Sensitivity — Total Capital Required")
    mults = np.arange(1.1, 3.1, 0.1)
    cap_req = [
        sum(base_lot * (m ** i) for i in range(grid_levels))
        for m in mults
    ]
    fig5 = go.Figure()
    fig5.add_trace(go.Scatter(x=mults, y=cap_req, mode="lines+markers",
                              line=dict(color="#ffa657", width=2)))
    fig5.add_vline(x=multiplier, line_dash="dot", line_color="#3fb950",
                   annotation_text=f"Current {multiplier}×")
    fig5.add_hline(y=account_size * max_drawdown / 100, line_dash="dash",
                   line_color="#f85149", annotation_text="Max loss budget")
    fig5.update_layout(
        height=240, template="plotly_dark", paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22", margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Multiplier", yaxis_title="Capital Required ($)",
    )
    st.plotly_chart(fig5, width='stretch')


# ══════════════════════════════════════════════
# TAB 4 — STOCK SCREENER / PICKING GUIDE
# ══════════════════════════════════════════════
with tab4:
    st.subheader(f"Stock Suitability Score — {ticker_sym}")

    grade_color = {"A": "🟢", "B": "🟡", "C": "🟠", "D": "🔴"}
    g = score_data["grade"][0]
    st.markdown(f"### {grade_color.get(g,'⚪')} Grade: **{score_data['grade']}**  "
                f"({score_data['score']}/{score_data['max']} points)")

    for r in score_data["reasons"]:
        st.markdown(f"- {r}")

    st.divider()
    st.subheader("📖 How to Pick Stocks for Martingale Grid Trading")

    with st.expander("1️⃣  Mean-Reversion Profile (most important)", expanded=True):
        st.markdown("""
Martingale Grid works **only** when price oscillates around a stable range.
You are betting that each dip recovers. Look for:

| Criterion | Target |
|-----------|--------|
| Bollinger Band Width | Contracting or neutral (not expanding into trend) |
| ADX (Average Directional Index) | **< 25** (no strong trend) |
| RSI | Between 35–65 (no extreme momentum) |
| Price vs. 50-SMA | Within ±5% (mean-reverting) |

**Avoid:** Stocks in strong downtrends, earnings-driven momentum names,
micro-caps, or anything with an upcoming binary catalyst (FDA, merger vote).
        """)

    with st.expander("2️⃣  Volatility Sweet Spot"):
        st.markdown(f"""
| Annualized Vol | Grid Verdict |
|---------------|-------------|
| < 15% | ❌ Too quiet — grid profits too thin to cover costs |
| **15–35%** | ✅ **Ideal** — enough oscillation, manageable gaps |
| 35–50% | ⚠️ Viable — use wider spacing (1.5–3%) |
| > 50% | ❌ Dangerous — gaps can skip levels entirely |

**Current {ticker_sym} ann. vol: {metrics['ann_vol']:.1f}%** → suggested spacing: {suggested:.1f}%

**Rule of thumb:** Set grid spacing ≈ 0.5–1× the 14-day ATR as a % of price.
ATR tells you the *expected daily range* — your grid should be slightly tighter
to catch intraday swings, or wider to catch multi-day mean-reversions.
        """)

    with st.expander("3️⃣  Liquidity & Market Cap"):
        st.markdown(f"""
| Market Cap | Verdict | Reason |
|-----------|---------|--------|
| > $10B (large-cap) | ✅ Best | Tight spreads, no manipulation, gaps rare |
| $2–10B (mid-cap) | ⚠️ OK | Slightly wider spreads |
| < $2B (small-cap) | ❌ Avoid | Gap-down risk, low volume at your levels |

**Also check:** Average daily volume > 1M shares. If a level fills on
thin volume the spread alone can negate your edge.

**{ticker_sym} market cap: {mc_s}**
        """)

    with st.expander("4️⃣  Sector & Macro Context"):
        st.markdown("""
**Best sectors for Martingale Grid:**
- 🏦 **Financials / Banks** — cyclical but stable long-term
- 🛢️ **Energy majors** — commodity range-bound over years
- 🛒 **Consumer Staples** — low beta, dividend cushion
- 📊 **ETFs (SPY, QQQ)** — no single-stock blow-up risk, most liquid

**Worst sectors:**
- 💊 **Biotech** — binary events cause 50%+ gaps
- 🚀 **High-growth tech** — trend too strong, no mean-reversion
- 🏗️ **Micro/nano cap** — illiquid, manipulable

**Macro filter:** Never run a Martingale Grid into a Fed rate-hike cycle
or recession — correlations go to 1 and every position loses simultaneously.
        """)

    with st.expander("5️⃣  Sizing the Grid to Your Account"):
        kelly_win  = 0.55
        kelly_rr   = total_tp / max(abs(max_loss), 1)
        kelly_f    = kelly_win - (1 - kelly_win) / kelly_rr if kelly_rr > 0 else 0
        half_kelly = max(0, kelly_f / 2) * 100
        st.markdown(f"""
**Full Kelly fraction:** {max(0, kelly_f*100):.1f}% of account per cycle  
**Half-Kelly (recommended):** {half_kelly:.1f}% of account per cycle

**Practical sizing rules:**
1. **Never risk more than 20% of account on a single grid** — total capital required
   across all levels ≤ 20% of account.
2. **Set a hard stop** at max drawdown (your "ruin price") — if price pierces it,
   close all positions. No exceptions.
3. **Start with 1× base lot, scale up only** after 3 profitable cycles.
4. **Keep 2× the total capital required in reserve** — the second grid is your
   averaging-down war chest.

Current setup: Total cap needed = **${total_cap:,.0f}** 
= **{total_cap/account_size*100:.1f}%** of your ${account_size:,} account.
{'✅ Within 20% guideline.' if total_cap/account_size < 0.2 else '⚠️ Exceeds 20% guideline — reduce base lot or levels.'}
        """)

    with st.expander("6️⃣  Quick Screening Checklist"):
        st.markdown("""
Before adding a stock to your grid universe, run through this checklist:

- [ ] Large-cap (>$10B) or liquid ETF
- [ ] Ann. volatility 15–35%
- [ ] ADX < 25 (no strong trend)
- [ ] RSI between 35–65
- [ ] Price within 5% of 50-SMA
- [ ] No earnings release within 30 days
- [ ] No pending M&A, FDA, or regulatory decision
- [ ] Daily volume > 1M shares
- [ ] Total grid capital < 20% of account
- [ ] Hard stop defined at max-drawdown level
        """)


# ══════════════════════════════════════════════
# TAB 5 — RISK ANALYSIS
# ══════════════════════════════════════════════
with tab5:
    st.subheader("Risk Analysis & Scenario Stress Test")

    # Scenario table
    scenarios = [
        ("Strong Rally",    entry_px * 1.04,  "Price up 4% from entry — no levels triggered"),
        ("Flat",            entry_px,          "Price at entry — no positions open"),
        ("Mild Dip",        entry_px * (1 - grid_spacing/100 * 2), f"2 levels triggered"),
        ("Mid Drawdown",    entry_px * (1 - grid_spacing/100 * (grid_levels//2)), f"{grid_levels//2} levels triggered"),
        ("Full Grid Fill",  entry_px * (1 - grid_spacing/100 * (grid_levels-1)), "All levels triggered"),
        ("Ruin Level",      entry_px * (1 - max_drawdown/100), "Max drawdown hit"),
    ]

    rows_ = []
    for name_, px_, desc_ in scenarios:
        triggered_ = grid[grid["Entry Price"] >= px_]
        n_trig = len(triggered_)
        if n_trig == 0:
            pnl_, cap_ = 0.0, 0.0
        else:
            last_ = triggered_.iloc[-1]
            cum_sh_ = triggered_["Shares"].sum()
            avg_e_  = triggered_["Cum. Cost"].iloc[-1] / cum_sh_
            pnl_    = (px_ - avg_e_) * cum_sh_
            cap_    = triggered_["Cum. Cost"].iloc[-1]
        rows_.append({
            "Scenario": name_, "Price": round(px_, 2),
            "Levels Hit": f"{n_trig}/{grid_levels}",
            "Capital Used ($)": round(cap_, 0),
            "Unrealized P&L ($)": round(pnl_, 0),
            "Note": desc_
        })

    sc_df = pd.DataFrame(rows_)

    def color_pnl(val):
        if isinstance(val, (int, float)):
            if val > 0:  return "color: #3fb950"
            if val < 0:  return "color: #f85149"
        return ""

    st.dataframe(
        sc_df.style.map(color_pnl, subset=["Unrealized P&L ($)"])
        .format({"Price": "${:.2f}", "Capital Used ($)": "${:,.0f}",
                 "Unrealized P&L ($)": "${:,.0f}"}),
        width='stretch', hide_index=True
    )

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Expected Value Calculator")
        win_rate = st.slider("Assumed win rate (%)", 30, 80, 55)
        avg_win  = total_tp
        avg_loss = abs(max_loss) if max_loss < 0 else total_tp * 0.5
        ev = (win_rate/100) * avg_win - (1 - win_rate/100) * avg_loss

        st.metric("Expected Value per Cycle",
                  f"{'+'if ev>=0 else ''} ${ev:,.0f}",
                  f"Win: +${avg_win:,.0f}  |  Loss: -${avg_loss:,.0f}")

        if ev > 0:
            st.success(f"Positive EV at {win_rate}% win rate ✅")
        else:
            st.error(f"Negative EV at {win_rate}% win rate ❌ — raise win rate or reduce multiplier")

    with col2:
        st.subheader("Ruin Probability Estimate")
        st.markdown("""
Martingale's **gambler's ruin** formula for a finite bankroll:
$$P(\\text{ruin}) = \\left(\\frac{q}{p}\\right)^{N}$$
where *p* = win prob, *q* = loss prob, *N* = cycles until bankroll exhausted.
        """)
        p_win = win_rate / 100
        p_los = 1 - p_win
        if p_win > 0 and p_los > 0 and p_win != 0.5:
            n_cycles = int(account_size / (total_cap + 1e-9))
            p_ruin = (p_los / p_win) ** n_cycles if p_win > p_los else 1.0
            p_ruin = min(p_ruin, 1.0)
            st.metric("Estimated Ruin Probability",
                      f"{p_ruin*100:.2f}%",
                      f"Over {n_cycles} cycles")
            if p_ruin < 0.05:
                st.success("Low ruin probability ✅")
            elif p_ruin < 0.20:
                st.warning("Moderate ruin probability ⚠️")
            else:
                st.error("High ruin probability — reduce risk ❌")

    st.divider()
    st.subheader("⚠️ Key Risk Warnings")
    warnings_list = []
    if total_cap / account_size > 0.3:
        warnings_list.append("🔴 Capital required exceeds 30% of account — reduce base lot or grid levels")
    if multiplier > 2.5:
        warnings_list.append("🔴 Multiplier > 2.5× — exponential growth; ruin risk is substantial")
    if metrics["ann_vol"] > 45:
        warnings_list.append("🟠 High volatility — price may gap through levels; use wider spacing")
    if grid_levels > 8:
        warnings_list.append("🟠 Many levels — deep drawdown could lock capital for extended periods")
    if score_data["score"] < 4:
        warnings_list.append(f"🔴 {ticker_sym} scores {score_data['score']}/8 for grid suitability — consider a different stock")
    if not warnings_list:
        st.success("✅ Parameters look reasonable. Always use a hard stop-loss.")
    for w in warnings_list:
        st.warning(w)


# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.divider()
st.caption(
    "⚠️ **Disclaimer:** This dashboard is for educational and research purposes only. "
    "Martingale strategies carry significant risk of total capital loss. "
    "Past performance does not guarantee future results. Not financial advice."
)
