"""
India Martingale Grid Trading Dashboard — Streamlit
============================================================
Focused on NSE/BSE Large & Mid Cap Indian Stocks

SETUP:
  python3 -m venv ~/venv/martingale
  source ~/venv/martingale/bin/activate
  pip install streamlit plotly pandas numpy yfinance
  streamlit run india_martingale_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="India Martingale Grid Trader",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .block-container { padding-top: 1.5rem; }
  div[data-testid="metric-container"] {
    background: #0f1923;
    border: 1px solid #1e3a5f;
    border-radius: 8px;
    padding: 12px 16px;
  }
  .stTabs [data-baseweb="tab"] { font-size: 13px; font-weight: 500; }
  .india-header {
    background: linear-gradient(135deg, #FF6600 0%, #FF9933 40%, #FFFFFF 60%, #138808 80%, #000080 100%);
    padding: 3px 0;
    margin-bottom: 0;
  }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# INDIAN STOCK UNIVERSE — 50 curated stocks
# Tickers use Yahoo Finance format (.NS = NSE, .BO = BSE)
# ─────────────────────────────────────────────
INDIAN_STOCKS = {
    # ── TIER 1: BEST (A Grade) ──────────────────────────────────────
    "RELIANCE — Reliance Industries":         "RELIANCE.NS",
    "HDFCBANK — HDFC Bank":                   "HDFCBANK.NS",
    "INFY — Infosys":                         "INFY.NS",
    "TCS — Tata Consultancy Services":        "TCS.NS",
    "ICICIBANK — ICICI Bank":                 "ICICIBANK.NS",
    "HINDUNILVR — Hindustan Unilever":        "HINDUNILVR.NS",
    "ITC — ITC Limited":                      "ITC.NS",
    "SBIN — State Bank of India":             "SBIN.NS",
    "KOTAKBANK — Kotak Mahindra Bank":        "KOTAKBANK.NS",
    "AXISBANK — Axis Bank":                   "AXISBANK.NS",
    "LT — Larsen & Toubro":                   "LT.NS",
    "BAJFINANCE — Bajaj Finance":             "BAJFINANCE.NS",
    "ASIANPAINT — Asian Paints":              "ASIANPAINT.NS",
    "MARUTI — Maruti Suzuki":                 "MARUTI.NS",
    "NESTLEIND — Nestle India":               "NESTLEIND.NS",
    "WIPRO — Wipro":                          "WIPRO.NS",
    "HCLTECH — HCL Technologies":             "HCLTECH.NS",
    "TITAN — Titan Company":                  "TITAN.NS",
    "SUNPHARMA — Sun Pharmaceuticals":        "SUNPHARMA.NS",
    "DRREDDY — Dr Reddy's Laboratories":      "DRREDDY.NS",
    # ── TIER 2: GOOD (B Grade) ──────────────────────────────────────
    "ONGC — Oil & Natural Gas Corp":          "ONGC.NS",
    "NTPC — NTPC Limited":                    "NTPC.NS",
    "POWERGRID — Power Grid Corp":            "POWERGRID.NS",
    "COALINDIA — Coal India":                 "COALINDIA.NS",
    "BPCL — Bharat Petroleum":                "BPCL.NS",
    "IOC — Indian Oil Corporation":           "IOC.NS",
    "BAJAJFINSV — Bajaj Finserv":             "BAJAJFINSV.NS",
    "TECHM — Tech Mahindra":                  "TECHM.NS",
    "ULTRACEMCO — UltraTech Cement":          "ULTRACEMCO.NS",
    "GRASIM — Grasim Industries":             "GRASIM.NS",
    "HINDALCO — Hindalco Industries":         "HINDALCO.NS",
    "TATASTEEL — Tata Steel":                 "TATASTEEL.NS",
    "JSWSTEEL — JSW Steel":                   "JSWSTEEL.NS",
    "CIPLA — Cipla":                          "CIPLA.NS",
    "DIVISLAB — Divi's Laboratories":         "DIVISLAB.NS",
    "ADANIPORTS — Adani Ports":               "ADANIPORTS.NS",
    "INDUSINDBK — IndusInd Bank":             "INDUSINDBK.NS",
    "BRITANNIA — Britannia Industries":       "BRITANNIA.NS",
    "EICHERMOT — Eicher Motors":              "EICHERMOT.NS",
    "HEROMOTOCO — Hero MotoCorp":             "HEROMOTOCO.NS",
    # ── TIER 3: MEDIUM (C Grade) ────────────────────────────────────
    "TATAMOTORS — Tata Motors":               "TATAMOTORS.NS",
    "M&M — Mahindra & Mahindra":              "M&M.NS",
    "BHARTIARTL — Bharti Airtel":             "BHARTIARTL.NS",
    "VEDL — Vedanta":                         "VEDL.NS",
    "SAIL — Steel Authority of India":        "SAIL.NS",
    "PNB — Punjab National Bank":             "PNB.NS",
    "BANKBARODA — Bank of Baroda":            "BANKBARODA.NS",
    "TATACONSUM — Tata Consumer Products":    "TATACONSUM.NS",
    "APOLLOHOSP — Apollo Hospitals":          "APOLLOHOSP.NS",
    "PIDILITIND — Pidilite Industries":       "PIDILITIND.NS",
    # ── INDEX ETFs ──────────────────────────────────────────────────
    "NIFTYBEES — Nippon Nifty BeES ETF":      "NIFTYBEES.NS",
    "JUNIORBEES — Nippon Junior BeES ETF":    "JUNIORBEES.NS",
    "Custom…": "CUSTOM",
}

# Grade classification for screener
STOCK_GRADES = {
    "RELIANCE.NS": "A", "HDFCBANK.NS": "A", "INFY.NS": "A",
    "TCS.NS": "A", "ICICIBANK.NS": "A", "HINDUNILVR.NS": "A",
    "ITC.NS": "A", "SBIN.NS": "A", "KOTAKBANK.NS": "A",
    "AXISBANK.NS": "A", "LT.NS": "A", "BAJFINANCE.NS": "A",
    "ASIANPAINT.NS": "A", "MARUTI.NS": "A", "NESTLEIND.NS": "A",
    "WIPRO.NS": "A", "HCLTECH.NS": "A", "TITAN.NS": "A",
    "SUNPHARMA.NS": "A", "DRREDDY.NS": "A",
    "ONGC.NS": "B", "NTPC.NS": "B", "POWERGRID.NS": "B",
    "COALINDIA.NS": "B", "BPCL.NS": "B", "IOC.NS": "B",
    "BAJAJFINSV.NS": "B", "TECHM.NS": "B", "ULTRACEMCO.NS": "B",
    "GRASIM.NS": "B", "HINDALCO.NS": "B", "TATASTEEL.NS": "B",
    "JSWSTEEL.NS": "B", "CIPLA.NS": "B", "DIVISLAB.NS": "B",
    "ADANIPORTS.NS": "B", "INDUSINDBK.NS": "B", "BRITANNIA.NS": "B",
    "EICHERMOT.NS": "B", "HEROMOTOCO.NS": "B",
    "TATAMOTORS.NS": "C", "M&M.NS": "C", "BHARTIARTL.NS": "C",
    "VEDL.NS": "C", "SAIL.NS": "C", "PNB.NS": "C",
    "BANKBARODA.NS": "C", "TATACONSUM.NS": "C",
    "APOLLOHOSP.NS": "C", "PIDILITIND.NS": "C",
    "NIFTYBEES.NS": "A", "JUNIORBEES.NS": "A",
}

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.markdown("## 🇮🇳 India Martingale Grid")
st.sidebar.markdown("*NSE/BSE Large & Mid Cap*")
st.sidebar.divider()

st.sidebar.subheader("📈 Stock Selection")
selected_label = st.sidebar.selectbox("Select Stock", list(INDIAN_STOCKS.keys()), index=0)
ticker_sym = INDIAN_STOCKS[selected_label]
if ticker_sym == "CUSTOM":
    ticker_sym = st.sidebar.text_input("Enter NSE ticker (add .NS)", value="WIPRO.NS").upper()

exchange = "NSE" if ticker_sym.endswith(".NS") else "BSE" if ticker_sym.endswith(".BO") else "NSE"
lookback_days = st.sidebar.slider("Price history (days)", 60, 365, 180)

st.sidebar.subheader("🔲 Grid Parameters")
grid_levels  = st.sidebar.slider("Grid levels",       3, 12, 6)
grid_spacing = st.sidebar.slider("Grid spacing (%)",  0.5, 5.0, 1.5, 0.1)
take_profit  = st.sidebar.slider("Take profit (%)",   1.0, 10.0, 2.5, 0.5)

st.sidebar.subheader("🔁 Martingale Parameters")
base_lot     = st.sidebar.number_input("Base lot size (₹)", 1000, 500000, 10000, 1000)
multiplier   = st.sidebar.slider("Multiplier",         1.1, 3.0, 2.0, 0.1)
account_size = st.sidebar.number_input("Account size (₹)", 50000, 50000000, 500000, 10000)
max_drawdown = st.sidebar.slider("Max drawdown (%)",   5, 50, 20)

st.sidebar.divider()
st.sidebar.markdown("""
**📋 NSE Market Hours**
Mon–Fri: 9:15 AM – 3:30 PM IST
Pre-open: 9:00–9:15 AM
""")
st.sidebar.caption("⚠️ For educational purposes only. Not SEBI investment advice.")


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
        return yf.Ticker(ticker).info
    except Exception:
        return {}


# ─────────────────────────────────────────────
# CORE COMPUTATION
# ─────────────────────────────────────────────
def compute_grid(entry_price, spacing_pct, n_levels, tp_pct, base, mult):
    rows = []
    cum_lots = 0.0
    cum_cost = 0.0
    for i in range(n_levels):
        price     = entry_price * ((1 - spacing_pct / 100) ** i)
        lot_inr   = base * (mult ** i)
        shares    = lot_inr / price
        cum_lots += shares
        cum_cost += lot_inr
        avg_entry = cum_cost / cum_lots
        tp_price  = avg_entry * (1 + tp_pct / 100)
        tp_profit = (tp_price - avg_entry) * cum_lots
        rows.append({
            "Level":       i + 1,
            "Entry (₹)":   round(price, 2),
            "Lot (₹)":     round(lot_inr, 0),
            "Shares":      round(shares, 2),
            "Level Cost":  round(lot_inr, 0),
            "Cum. Cost":   round(cum_cost, 0),
            "Avg Entry":   round(avg_entry, 2),
            "TP Price":    round(tp_price, 2),
            "TP Profit":   round(tp_profit, 0),
            "% from Entry": round((price / entry_price - 1) * 100, 2),
        })
    return pd.DataFrame(rows)


def compute_pnl_curve(grid, price_range):
    pnls = []
    for px in price_range:
        triggered = grid[grid["Entry (₹)"] >= px]
        if triggered.empty:
            pnls.append(0.0)
        else:
            cum_sh  = triggered["Shares"].sum()
            avg_e   = triggered["Cum. Cost"].iloc[-1] / cum_sh
            pnls.append((px - avg_e) * cum_sh)
    return np.array(pnls)


def compute_metrics(df):
    if df.empty or len(df) < 20:
        return {}
    close = df["Close"].squeeze()
    high  = df["High"].squeeze()
    low   = df["Low"].squeeze()
    ret   = close.pct_change().dropna()

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs()
    ], axis=1).max(axis=1)
    atr14 = float(tr.rolling(14).mean().iloc[-1])

    ann_vol   = float(ret.std() * np.sqrt(252) * 100)
    daily_vol = float(ret.std() * 100)
    sharpe    = float((ret.mean() / ret.std()) * np.sqrt(252)) if ret.std() > 0 else 0

    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    rsi   = float((100 - 100 / (1 + rs)).iloc[-1])

    sma20 = float(close.rolling(20).mean().iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else None
    sma200= float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None

    # Delivery volume proxy: use volume std deviation
    avg_vol = float(df["Volume"].squeeze().rolling(20).mean().iloc[-1])

    return {
        "atr14":    round(atr14, 2),
        "ann_vol":  round(ann_vol, 2),
        "daily_vol":round(daily_vol, 2),
        "sharpe":   round(sharpe, 2),
        "rsi":      round(rsi, 1),
        "sma20":    round(sma20, 2),
        "sma50":    round(sma50, 2) if sma50 else None,
        "sma200":   round(sma200, 2) if sma200 else None,
        "last":     round(float(close.iloc[-1]), 2),
        "52w_high": round(float(close.tail(252).max()), 2),
        "52w_low":  round(float(close.tail(252).min()), 2),
        "avg_vol":  round(avg_vol, 0),
    }


def suggest_spacing(atr, entry):
    return max(0.5, min(5.0, round((atr / entry) * 100, 2)))


def score_stock(metrics, info, ticker):
    score   = 0
    reasons = []

    # Pre-assigned grade from curated list
    preset = STOCK_GRADES.get(ticker, None)

    vol = metrics.get("ann_vol", 0)
    if 15 <= vol <= 35:
        score += 2; reasons.append("✅ Annualised vol 15–35% — ideal for NSE grid trading")
    elif 35 < vol <= 50:
        score += 1; reasons.append("⚠️ Vol 35–50% — viable, use 2–3% spacing")
    else:
        reasons.append("❌ Volatility out of range — grid profits thin or gaps too risky")

    rsi = metrics.get("rsi", 50)
    if 40 <= rsi <= 60:
        score += 2; reasons.append("✅ RSI neutral (40–60) — range-bound conditions")
    elif rsi < 35:
        score += 1; reasons.append("⚠️ RSI oversold — potential bounce but caution")
    elif rsi > 65:
        reasons.append("⚠️ RSI elevated — momentum may override mean-reversion")

    mktcap = info.get("marketCap", 0)
    if mktcap > 500e9:  # > ₹50,000 Cr
        score += 2; reasons.append("✅ Large-cap (>₹50,000 Cr) — high NSE liquidity")
    elif mktcap > 100e9:  # > ₹10,000 Cr
        score += 1; reasons.append("⚠️ Mid-cap (₹10,000–50,000 Cr) — acceptable liquidity")
    else:
        reasons.append("❌ Small-cap — liquidity risk on NSE grid orders")

    sma50 = metrics.get("sma50"); last = metrics.get("last")
    if sma50 and last:
        if sma50 * 0.95 < last < sma50 * 1.05:
            score += 1; reasons.append("✅ Price within 5% of 50-SMA — range-bound")
        elif last < sma50 * 0.90:
            reasons.append("⚠️ Price >10% below 50-SMA — possible downtrend")

    beta = info.get("beta", 1.0) or 1.0
    if 0.5 <= beta <= 1.3:
        score += 1; reasons.append("✅ Beta 0.5–1.3 — stable relative to Nifty 50")
    else:
        reasons.append(f"⚠️ Beta {beta:.1f} — high beta amplifies adverse moves")

    # NSE-specific: circuit filter warning
    reasons.append("📌 NSE Circuit filter: Check 5%/10%/20% circuit limits before grid setup")
    # T+1 settlement
    reasons.append("📌 NSE T+1 settlement: Grid fills settle next trading day")

    grade = "A — Excellent" if score >= 7 else \
            "B — Good"      if score >= 5 else \
            "C — Caution"   if score >= 3 else \
            "D — Avoid"
    return {"score": score, "max": 8, "grade": grade, "reasons": reasons}


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
with st.spinner(f"Fetching {ticker_sym} from NSE…"):
    df      = fetch_price_data(ticker_sym, lookback_days)
    info    = fetch_info(ticker_sym)

if df.empty:
    st.error(f"Could not fetch **{ticker_sym}**. Ensure the ticker ends with **.NS** (NSE) or **.BO** (BSE).")
    st.info("Example: RELIANCE.NS, HDFCBANK.NS, TCS.NS")
    st.stop()

metrics    = compute_metrics(df)
entry_px   = metrics["last"]
grid       = compute_grid(entry_px, grid_spacing, grid_levels, take_profit, base_lot, multiplier)
score_data = score_stock(metrics, info, ticker_sym)
suggested  = suggest_spacing(metrics["atr14"], entry_px)


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
name = info.get("shortName", ticker_sym.replace(".NS","").replace(".BO",""))
mc   = info.get("marketCap", 0)
# Convert to Indian crores/lakhs
if mc > 1e12:
    mc_s = f"₹{mc/1e12:.2f}L Cr"
elif mc > 1e9:
    mc_s = f"₹{mc/1e9:.0f} Cr"
else:
    mc_s = "—"

sector = info.get("sector", "—")

st.markdown('<div class="india-header"></div>', unsafe_allow_html=True)
st.title(f"🇮🇳 India Martingale Grid Trader — {name} ({ticker_sym})")
st.caption(
    f"Exchange: **{exchange}**  |  Sector: **{sector}**  |  Market Cap: **{mc_s}**  |  "
    f"LTP: **₹{entry_px:,.2f}**  |  52W Range: ₹{metrics['52w_low']:,.2f} – ₹{metrics['52w_high']:,.2f}  |  "
    f"ATR-14: ₹{metrics['atr14']:,.2f}  |  RSI: {metrics['rsi']}"
)

# ── Top metrics ──────────────────────────────
total_cap  = grid["Cum. Cost"].iloc[-1]
total_tp   = grid["TP Profit"].iloc[-1]
max_loss_px= entry_px * (1 - max_drawdown / 100)
last_row   = grid.iloc[-1]
cum_sh_all = last_row["Shares"] * grid_levels
max_loss   = (max_loss_px - last_row["Avg Entry"]) * cum_sh_all

c1,c2,c3,c4,c5,c6 = st.columns(6)
c1.metric("LTP (₹)",          f"₹{entry_px:,.2f}")
c2.metric("Capital Required", f"₹{total_cap:,.0f}", f"{total_cap/account_size*100:.1f}% of account")
c3.metric("Max TP Profit",    f"₹{total_tp:,.0f}",  f"All {grid_levels} levels → TP")
c4.metric("Ann. Volatility",  f"{metrics['ann_vol']:.1f}%", f"ATR: ₹{metrics['atr14']:,.2f}")
c5.metric("Suggested Spacing",f"{suggested:.1f}%",  f"Based on ATR-14")
c6.metric("Grid Score",       score_data['grade'].split('—')[0].strip(),
          score_data['grade'].split('—')[1].strip() if '—' in score_data['grade'] else "")

st.divider()

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Price Chart",
    "🔲 Grid Levels",
    "📊 Visualizer",
    "🏆 Stock Universe",
    "🎯 Screener",
    "⚠️ Risk Analysis",
])


# ══════════════════════════════════════════════
# TAB 1 — PRICE CHART
# ══════════════════════════════════════════════
with tab1:
    st.subheader(f"NSE Price Chart — {name}")
    st.caption(f"ATR-suggested spacing: **{suggested:.1f}%** | Current setting: **{grid_spacing:.1f}%**")

    close  = df["Close"].squeeze()
    sma20s = close.rolling(20).mean()
    sma50s = close.rolling(50).mean()
    sma200s= close.rolling(200).mean()
    bb_mid = sma20s
    bb_std = close.rolling(20).std()
    bb_up  = bb_mid + 2 * bb_std
    bb_dn  = bb_mid - 2 * bb_std

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        row_heights=[0.60, 0.20, 0.20],
                        vertical_spacing=0.03,
                        subplot_titles=["", "Volume", "RSI-14"])

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"].squeeze(),
        high=df["High"].squeeze(), low=df["Low"].squeeze(),
        close=close, name="Price",
        increasing_line_color="#00C176", decreasing_line_color="#FF4444"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=bb_up, line=dict(color="rgba(99,179,237,0.3)", width=1), name="BB Upper", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=bb_dn, line=dict(color="rgba(99,179,237,0.3)", width=1), fill="tonexty", fillcolor="rgba(99,179,237,0.05)", name="BB Lower", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=sma20s, line=dict(color="#F6AD55", width=1.2), name="SMA-20"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=sma50s, line=dict(color="#63B3ED", width=1.2), name="SMA-50"), row=1, col=1)
    if sma200s is not None:
        fig.add_trace(go.Scatter(x=df.index, y=sma200s, line=dict(color="#FC8181", width=1.2, dash="dot"), name="SMA-200"), row=1, col=1)

    # Grid lines
    grid_colors = ["#00C176","#26D980","#68D391","#F6AD55","#FC8181","#F56565","#E53E3E","#C53030","#9B2C2C","#7B341E","#742A2A","#553C2A"]
    for i, row_ in grid.iterrows():
        col_ = grid_colors[min(i, len(grid_colors)-1)]
        fig.add_hline(y=row_["Entry (₹)"], line_dash="dot", line_color=col_, line_width=1,
                      annotation_text=f" L{row_['Level']} ₹{row_['Entry (₹)']:,.0f}",
                      annotation_position="right", row=1, col=1)

    # Volume
    vol_col = ["#00C176" if c >= o else "#FF4444" for c, o in zip(df["Close"].squeeze(), df["Open"].squeeze())]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"].squeeze(), marker_color=vol_col, name="Volume", opacity=0.7), row=2, col=1)

    # RSI
    delta_ = close.diff()
    gain_  = delta_.clip(lower=0).rolling(14).mean()
    loss_  = (-delta_.clip(upper=0)).rolling(14).mean()
    rs_    = gain_ / loss_.replace(0, np.nan)
    rsi_   = 100 - 100 / (1 + rs_)
    fig.add_trace(go.Scatter(x=df.index, y=rsi_, line=dict(color="#B794F4", width=1.5), name="RSI-14"), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#FC8181", line_width=0.8, row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#68D391", line_width=0.8, row=3, col=1)
    fig.add_hline(y=50, line_dash="dot", line_color="#718096", line_width=0.6, row=3, col=1)

    fig.update_layout(
        height=620, template="plotly_dark",
        paper_bgcolor="#0a0f1e", plot_bgcolor="#0f1923",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.02, x=0, font_size=11),
        margin=dict(l=0, r=90, t=40, b=0),
        font_color="#CBD5E0",
    )
    fig.update_yaxes(gridcolor="#1a2744", tickfont_size=10)
    fig.update_xaxes(gridcolor="#1a2744")
    st.plotly_chart(fig, width='stretch')

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("SMA-20",  f"₹{metrics['sma20']:,.2f}")
    col_b.metric("SMA-50",  f"₹{metrics['sma50']:,.2f}" if metrics['sma50'] else "N/A")
    col_c.metric("SMA-200", f"₹{metrics['sma200']:,.2f}" if metrics['sma200'] else "N/A")
    col_d.metric("Daily Vol", f"{metrics['daily_vol']:.2f}%")


# ══════════════════════════════════════════════
# TAB 2 — GRID LEVELS
# ══════════════════════════════════════════════
with tab2:
    st.subheader("Grid Order Table (NSE)")
    st.info(f"**Settlement:** NSE T+1 | **Multiplier:** {multiplier}× | **Base Lot:** ₹{base_lot:,} | **TP target:** +{take_profit}% above avg entry")

    # Circuit filter warning
    circuit_pct = grid["% from Entry"].iloc[-1]
    if abs(circuit_pct) >= 20:
        st.error(f"⚠️ Level {grid_levels} is {circuit_pct:.1f}% from entry — may breach NSE 20% circuit filter. Reduce levels or spacing.")
    elif abs(circuit_pct) >= 10:
        st.warning(f"⚠️ Level {grid_levels} is {circuit_pct:.1f}% from entry — approaching NSE 10% circuit limit.")

    def color_grid_rows(row):
        pct = abs(row["% from Entry"])
        if pct < 2:   return ["background-color: #0d2e1a"] * len(row)
        elif pct < 4: return ["background-color: #2e2a0d"] * len(row)
        else:         return ["background-color: #2e0d0d"] * len(row)

    display = grid.copy()
    display["Cap %"] = (display["Level Cost"] / total_cap * 100).round(1)

    styled = display.style.apply(color_grid_rows, axis=1).format({
        "Entry (₹)": "₹{:,.2f}", "Lot (₹)": "₹{:,.0f}",
        "Shares": "{:.2f}", "Level Cost": "₹{:,.0f}",
        "Cum. Cost": "₹{:,.0f}", "Avg Entry": "₹{:,.2f}",
        "TP Price": "₹{:,.2f}", "TP Profit": "₹{:,.0f}",
        "% from Entry": "{:.2f}%", "Cap %": "{:.1f}%"
    })
    st.dataframe(styled, width='stretch', hide_index=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Capital (₹)", f"₹{total_cap:,.0f}")
    c2.metric("Total TP Profit",   f"₹{total_tp:,.0f}")
    c3.metric("Deepest Level",     f"₹{grid['Entry (₹)'].iloc[-1]:,.2f}")
    c4.metric("Circuit Check",     f"{circuit_pct:.1f}% from entry",
              "✅ Safe" if abs(circuit_pct) < 10 else "⚠️ Check circuit limits")


# ══════════════════════════════════════════════
# TAB 3 — VISUALIZER
# ══════════════════════════════════════════════
with tab3:
    st.subheader("Strategy Visualizer")
    col_l, col_r = st.columns(2)

    with col_l:
        st.caption("Position Size per Level (₹)")
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=[f"L{r}" for r in grid["Level"]], y=grid["Lot (₹)"],
            marker_color=grid_colors[:len(grid)],
            text=[f"₹{v:,.0f}" for v in grid["Lot (₹)"]], textposition="outside",
            name="Lot (₹)"
        ))
        fig2.add_trace(go.Scatter(
            x=[f"L{r}" for r in grid["Level"]], y=grid["Cum. Cost"],
            mode="lines+markers", name="Cum. Cost (₹)",
            line=dict(color="#63B3ED", width=2), yaxis="y2"
        ))
        fig2.update_layout(
            height=280, template="plotly_dark", paper_bgcolor="#0a0f1e", plot_bgcolor="#0f1923",
            margin=dict(l=0, r=0, t=10, b=0),
            yaxis=dict(tickprefix="₹", tickformat=",.0f"),
            yaxis2=dict(overlaying="y", side="right", showgrid=False, tickprefix="₹", tickformat=",.0f"),
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig2, width='stretch')

    with col_r:
        st.caption("P&L vs. Price (₹)")
        lo = entry_px * (1 - (grid_spacing / 100) * (grid_levels + 2))
        hi = entry_px * 1.06
        px_range = np.linspace(lo, hi, 200)
        pnl_vals = compute_pnl_curve(grid, px_range)

        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=px_range, y=pnl_vals, mode="lines",
            line=dict(color="#63B3ED", width=2),
            fill="tozeroy", fillcolor="rgba(99,179,237,0.08)"
        ))
        fig3.add_hline(y=0, line_dash="dash", line_color="#F6AD55", line_width=1)
        fig3.add_vline(x=entry_px, line_dash="dot", line_color="#00C176",
                       annotation_text="Entry", line_width=1)
        fig3.update_layout(
            height=280, template="plotly_dark", paper_bgcolor="#0a0f1e", plot_bgcolor="#0f1923",
            margin=dict(l=0, r=0, t=10, b=0),
            xaxis=dict(tickprefix="₹", tickformat=",.0f"),
            yaxis=dict(tickprefix="₹", tickformat=",.0f"),
        )
        st.plotly_chart(fig3, width='stretch')

    st.caption("Capital Allocation per Level")
    cap_pct = (grid["Level Cost"] / total_cap * 100).round(1)
    fig4 = go.Figure(go.Bar(
        x=[f"Level {i+1}" for i in range(len(grid))], y=cap_pct,
        marker_color=grid_colors[:len(grid)],
        text=[f"{v:.1f}%" for v in cap_pct], textposition="outside"
    ))
    fig4.update_layout(
        height=250, template="plotly_dark", paper_bgcolor="#0a0f1e", plot_bgcolor="#0f1923",
        margin=dict(l=0, r=0, t=10, b=0), yaxis_title="% of Total Capital"
    )
    st.plotly_chart(fig4, width='stretch')

    st.caption("Multiplier Sensitivity — Total Capital Required (₹)")
    mults   = np.arange(1.1, 3.1, 0.1)
    cap_req = [sum(base_lot * (m ** i) for i in range(grid_levels)) for m in mults]
    fig5 = go.Figure()
    fig5.add_trace(go.Scatter(x=mults, y=cap_req, mode="lines+markers", line=dict(color="#F6AD55", width=2)))
    fig5.add_vline(x=multiplier, line_dash="dot", line_color="#00C176", annotation_text=f"Current {multiplier}×")
    fig5.add_hline(y=account_size * max_drawdown / 100, line_dash="dash", line_color="#FC8181", annotation_text="Max loss budget")
    fig5.update_layout(
        height=230, template="plotly_dark", paper_bgcolor="#0a0f1e", plot_bgcolor="#0f1923",
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Multiplier", yaxis=dict(tickprefix="₹", tickformat=",.0f")
    )
    st.plotly_chart(fig5, width='stretch')


# ══════════════════════════════════════════════
# TAB 4 — INDIA STOCK UNIVERSE
# ══════════════════════════════════════════════
with tab4:
    st.subheader("🏆 50 Best Indian Stocks for Martingale Grid Trading")
    st.caption("Curated by sector, liquidity, volatility profile, and mean-reversion characteristics on NSE")

    UNIVERSE = [
        # ── TIER 1: A-GRADE ─────────────────────────────────────────────────────
        {"Rank":1,  "Ticker":"RELIANCE.NS",   "Company":"Reliance Industries",      "Sector":"Energy/Conglomerate",  "MCap":"₹18L+ Cr","Ann Vol":"22%","Beta":"1.0","Grade":"A","Notes":"Most liquid NSE stock. Conglomerate diversification reduces blow-up risk. Oscillates strongly."},
        {"Rank":2,  "Ticker":"HDFCBANK.NS",   "Company":"HDFC Bank",                "Sector":"Banking",              "MCap":"₹13L+ Cr","Ann Vol":"20%","Beta":"0.9","Grade":"A","Notes":"India's largest private bank. Tight spreads, massive F&O liquidity. Classic range trader."},
        {"Rank":3,  "Ticker":"ICICIBANK.NS",  "Company":"ICICI Bank",               "Sector":"Banking",              "MCap":"₹9L+ Cr", "Ann Vol":"24%","Beta":"1.1","Grade":"A","Notes":"High F&O interest, excellent liquidity. Tracks banking index closely — predictable oscillation."},
        {"Rank":4,  "Ticker":"INFY.NS",       "Company":"Infosys",                  "Sector":"IT Services",          "MCap":"₹6L+ Cr", "Ann Vol":"21%","Beta":"0.8","Grade":"A","Notes":"Global IT bellwether. INR/USD impact creates natural oscillation. Deep options market."},
        {"Rank":5,  "Ticker":"TCS.NS",        "Company":"Tata Consultancy Services","Sector":"IT Services",          "MCap":"₹13L+ Cr","Ann Vol":"19%","Beta":"0.7","Grade":"A","Notes":"Lowest beta in Nifty 50. Steady compounder. Grid works beautifully in sideways phases."},
        {"Rank":6,  "Ticker":"HINDUNILVR.NS", "Company":"Hindustan Unilever",       "Sector":"FMCG",                 "MCap":"₹5L+ Cr", "Ann Vol":"16%","Beta":"0.6","Grade":"A","Notes":"Lowest volatility FMCG. Near-perfect mean-reversion. Dividend adds cushion."},
        {"Rank":7,  "Ticker":"ITC.NS",        "Company":"ITC Limited",              "Sector":"FMCG/Conglomerate",    "MCap":"₹5L+ Cr", "Ann Vol":"18%","Beta":"0.7","Grade":"A","Notes":"High dividend yield (~3%) creates natural support. Very liquid. Moves in tight ranges."},
        {"Rank":8,  "Ticker":"KOTAKBANK.NS",  "Company":"Kotak Mahindra Bank",      "Sector":"Banking",              "MCap":"₹3.5L Cr","Ann Vol":"22%","Beta":"0.9","Grade":"A","Notes":"Premium private bank. Strong fundamental support at dips. Institutional ownership high."},
        {"Rank":9,  "Ticker":"AXISBANK.NS",   "Company":"Axis Bank",                "Sector":"Banking",              "MCap":"₹3.5L Cr","Ann Vol":"26%","Beta":"1.2","Grade":"A","Notes":"Higher beta than HDFC/ICICI — more grid opportunities but wider spacing needed (2%)."},
        {"Rank":10, "Ticker":"LT.NS",         "Company":"Larsen & Toubro",          "Sector":"Infrastructure",       "MCap":"₹4.5L Cr","Ann Vol":"23%","Beta":"1.1","Grade":"A","Notes":"India's infrastructure anchor. Capex cycle drives oscillation. F&O liquid."},
        {"Rank":11, "Ticker":"ASIANPAINT.NS", "Company":"Asian Paints",             "Sector":"Paints/FMCG",          "MCap":"₹2.5L Cr","Ann Vol":"20%","Beta":"0.8","Grade":"A","Notes":"Consumer staples with pricing power. Oscillates predictably around 52w mean."},
        {"Rank":12, "Ticker":"NESTLEIND.NS",  "Company":"Nestle India",             "Sector":"FMCG",                 "MCap":"₹2.2L Cr","Ann Vol":"15%","Beta":"0.5","Grade":"A","Notes":"Lowest beta on NSE. Slowest mover — ideal for tight 1% grid spacing."},
        {"Rank":13, "Ticker":"TITAN.NS",      "Company":"Titan Company",            "Sector":"Consumer Durables",    "MCap":"₹2.8L Cr","Ann Vol":"24%","Beta":"0.9","Grade":"A","Notes":"Jewelry + watches = stable consumer demand. Post-dip recovery very consistent."},
        {"Rank":14, "Ticker":"WIPRO.NS",      "Company":"Wipro",                    "Sector":"IT Services",          "MCap":"₹2.7L Cr","Ann Vol":"22%","Beta":"0.8","Grade":"A","Notes":"IT sector mean-reversion. Global deal wins/misses create rhythmic oscillation."},
        {"Rank":15, "Ticker":"HCLTECH.NS",    "Company":"HCL Technologies",         "Sector":"IT Services",          "MCap":"₹4.3L Cr","Ann Vol":"21%","Beta":"0.8","Grade":"A","Notes":"Strong dividend payer in IT. Oscillates around book value support reliably."},
        {"Rank":16, "Ticker":"SBIN.NS",       "Company":"State Bank of India",      "Sector":"PSU Banking",          "MCap":"₹7L+ Cr", "Ann Vol":"28%","Beta":"1.3","Grade":"A","Notes":"PSU bank with government backstop. High liquidity. Use 2% spacing for higher vol."},
        {"Rank":17, "Ticker":"BAJFINANCE.NS", "Company":"Bajaj Finance",            "Sector":"NBFC",                 "MCap":"₹4L+ Cr", "Ann Vol":"30%","Beta":"1.3","Grade":"A","Notes":"India's premier NBFC. Higher vol — premium Martingale returns possible. F&O liquid."},
        {"Rank":18, "Ticker":"MARUTI.NS",     "Company":"Maruti Suzuki",            "Sector":"Auto",                 "MCap":"₹3.5L Cr","Ann Vol":"22%","Beta":"0.9","Grade":"A","Notes":"Auto sector leader. Monsoon/festive cycles create predictable oscillation patterns."},
        {"Rank":19, "Ticker":"SUNPHARMA.NS",  "Company":"Sun Pharmaceuticals",      "Sector":"Pharma",               "MCap":"₹4L+ Cr", "Ann Vol":"23%","Beta":"0.7","Grade":"A","Notes":"Pharma sector is mean-reverting. No single FDA binary events for large Indian pharma."},
        {"Rank":20, "Ticker":"DRREDDY.NS",    "Company":"Dr Reddy's Laboratories",  "Sector":"Pharma",               "MCap":"₹1.1L Cr","Ann Vol":"22%","Beta":"0.6","Grade":"A","Notes":"Global generics — oscillates on US FDA news which is more predictable than US biotech."},
        # ── TIER 2: B-GRADE ─────────────────────────────────────────────────────
        {"Rank":21, "Ticker":"ONGC.NS",       "Company":"ONGC",                     "Sector":"PSU Oil & Gas",        "MCap":"₹3.5L Cr","Ann Vol":"28%","Beta":"1.1","Grade":"B","Notes":"Commodity-linked oscillation. Oil price cycles create excellent grid opportunities."},
        {"Rank":22, "Ticker":"NTPC.NS",       "Company":"NTPC",                     "Sector":"PSU Power",            "MCap":"₹3.5L Cr","Ann Vol":"24%","Beta":"0.8","Grade":"B","Notes":"Power utility — regulated revenues provide floor. Good for conservative grid."},
        {"Rank":23, "Ticker":"POWERGRID.NS",  "Company":"Power Grid Corp",          "Sector":"PSU Power",            "MCap":"₹2.8L Cr","Ann Vol":"22%","Beta":"0.7","Grade":"B","Notes":"Regulated monopoly. Very stable cash flows. Dividend yield supports dip-buying."},
        {"Rank":24, "Ticker":"COALINDIA.NS",  "Company":"Coal India",               "Sector":"PSU Mining",           "MCap":"₹2.5L Cr","Ann Vol":"26%","Beta":"0.9","Grade":"B","Notes":"Commodity stock but state-owned — floors exist. High dividend yield (8%+) supports."},
        {"Rank":25, "Ticker":"BPCL.NS",       "Company":"Bharat Petroleum",         "Sector":"PSU Oil Marketing",    "MCap":"₹1.3L Cr","Ann Vol":"30%","Beta":"1.1","Grade":"B","Notes":"OMC with commodity volatility. Govt pricing control limits downside — useful for grid."},
        {"Rank":26, "Ticker":"TECHM.NS",      "Company":"Tech Mahindra",            "Sector":"IT Services",          "MCap":"₹1.4L Cr","Ann Vol":"28%","Beta":"1.1","Grade":"B","Notes":"Mid-tier IT. Higher vol than TCS/Infy — more levels triggered, more TP opportunities."},
        {"Rank":27, "Ticker":"ULTRACEMCO.NS", "Company":"UltraTech Cement",         "Sector":"Cement",               "MCap":"₹2.5L Cr","Ann Vol":"24%","Beta":"1.0","Grade":"B","Notes":"Infrastructure cycle stock. Cement sector oscillates with construction activity."},
        {"Rank":28, "Ticker":"GRASIM.NS",     "Company":"Grasim Industries",        "Sector":"Cement/Diversified",   "MCap":"₹1.6L Cr","Ann Vol":"25%","Beta":"1.0","Grade":"B","Notes":"Aditya Birla Group flagship. Conglomerate diversification reduces blow-up risk."},
        {"Rank":29, "Ticker":"HINDALCO.NS",   "Company":"Hindalco Industries",      "Sector":"Metals/Aluminium",     "MCap":"₹1.4L Cr","Ann Vol":"32%","Beta":"1.3","Grade":"B","Notes":"Commodity metal. Use wider spacing (2.5%). Aluminium price cycles drive oscillation."},
        {"Rank":30, "Ticker":"TATASTEEL.NS",  "Company":"Tata Steel",               "Sector":"Steel",                "MCap":"₹1.8L Cr","Ann Vol":"35%","Beta":"1.4","Grade":"B","Notes":"Steel cycle stock. High vol — use 2.5–3% spacing. Strong brand limits real blowup."},
        {"Rank":31, "Ticker":"CIPLA.NS",      "Company":"Cipla",                    "Sector":"Pharma",               "MCap":"₹1.1L Cr","Ann Vol":"22%","Beta":"0.7","Grade":"B","Notes":"Respiratory specialist. Steady domestic pharma revenues. Good mean-reversion profile."},
        {"Rank":32, "Ticker":"DIVISLAB.NS",   "Company":"Divi's Laboratories",      "Sector":"Pharma/API",           "MCap":"₹1.1L Cr","Ann Vol":"24%","Beta":"0.7","Grade":"B","Notes":"API manufacturer — oscillates on export demand cycles. Lower binary event risk."},
        {"Rank":33, "Ticker":"ADANIPORTS.NS", "Company":"Adani Ports",              "Sector":"Infrastructure",       "MCap":"₹2.8L Cr","Ann Vol":"30%","Beta":"1.2","Grade":"B","Notes":"Port infrastructure monopoly in key locations. Use with caution — group event risk."},
        {"Rank":34, "Ticker":"INDUSINDBK.NS", "Company":"IndusInd Bank",            "Sector":"Private Banking",      "MCap":"₹0.9L Cr","Ann Vol":"35%","Beta":"1.4","Grade":"B","Notes":"Volatile private bank. High ATR creates large TP profits — but wider spacing essential."},
        {"Rank":35, "Ticker":"BRITANNIA.NS",  "Company":"Britannia Industries",     "Sector":"FMCG",                 "MCap":"₹1.2L Cr","Ann Vol":"18%","Beta":"0.6","Grade":"B","Notes":"Biscuit FMCG — stable consumer demand. Lower vol but reliable mean-reversion."},
        {"Rank":36, "Ticker":"EICHERMOT.NS",  "Company":"Eicher Motors (RE)",       "Sector":"Auto/2-Wheeler",       "MCap":"₹1.2L Cr","Ann Vol":"24%","Beta":"0.9","Grade":"B","Notes":"Royal Enfield parent. Premium 2W segment — aspirational demand is stable. Good grid stock."},
        {"Rank":37, "Ticker":"HEROMOTOCO.NS", "Company":"Hero MotoCorp",            "Sector":"Auto/2-Wheeler",       "MCap":"₹0.8L Cr","Ann Vol":"22%","Beta":"0.8","Grade":"B","Notes":"Mass-market 2W leader. Rural India exposure creates cyclical but recoverable dips."},
        {"Rank":38, "Ticker":"BAJAJFINSV.NS", "Company":"Bajaj Finserv",            "Sector":"NBFC/Insurance",       "MCap":"₹2.5L Cr","Ann Vol":"26%","Beta":"1.1","Grade":"B","Notes":"Insurance + lending conglomerate. Diversification reduces single-sector blow-up risk."},
        {"Rank":39, "Ticker":"JSWSTEEL.NS",   "Company":"JSW Steel",                "Sector":"Steel",                "MCap":"₹2L+ Cr", "Ann Vol":"32%","Beta":"1.3","Grade":"B","Notes":"Steel giant. Commodity cycle creates reliable dips. Use 2.5% spacing."},
        {"Rank":40, "Ticker":"IOC.NS",        "Company":"Indian Oil Corp",          "Sector":"PSU Oil Marketing",    "MCap":"₹1.9L Cr","Ann Vol":"29%","Beta":"1.0","Grade":"B","Notes":"Largest OMC. Government dividend policy creates strong support levels."},
        # ── TIER 3: C-GRADE ─────────────────────────────────────────────────────
        {"Rank":41, "Ticker":"TATAMOTORS.NS", "Company":"Tata Motors",              "Sector":"Auto/EV",              "MCap":"₹2.7L Cr","Ann Vol":"38%","Beta":"1.5","Grade":"C","Notes":"JLR exposure creates GBP/macro risk. High vol — grid works but needs very wide spacing (3%)."},
        {"Rank":42, "Ticker":"BHARTIARTL.NS", "Company":"Bharti Airtel",            "Sector":"Telecom",              "MCap":"₹9L+ Cr", "Ann Vol":"25%","Beta":"0.8","Grade":"C","Notes":"Telecom oligopoly. Spectrum auction cycles drive volatility. Moderate for grid use."},
        {"Rank":43, "Ticker":"VEDL.NS",       "Company":"Vedanta",                  "Sector":"Metals/Mining",        "MCap":"₹1.8L Cr","Ann Vol":"40%","Beta":"1.5","Grade":"C","Notes":"Multi-metal commodity stock. Very high vol — specialist grid traders only. 3%+ spacing."},
        {"Rank":44, "Ticker":"APOLLOHOSP.NS", "Company":"Apollo Hospitals",         "Sector":"Healthcare",           "MCap":"₹0.9L Cr","Ann Vol":"26%","Beta":"0.9","Grade":"C","Notes":"Healthcare — less mean-reverting than pharma. Growth stock characteristics."},
        {"Rank":45, "Ticker":"TATACONSUM.NS", "Company":"Tata Consumer Products",   "Sector":"FMCG",                 "MCap":"₹0.8L Cr","Ann Vol":"24%","Beta":"0.8","Grade":"C","Notes":"Portfolio in transition. Acquisitions create event risk. Moderate grid candidate."},
        {"Rank":46, "Ticker":"PIDILITIND.NS", "Company":"Pidilite Industries",      "Sector":"Adhesives/Specialty",  "MCap":"₹1.4L Cr","Ann Vol":"22%","Beta":"0.7","Grade":"C","Notes":"Fevicol monopoly — very stable but low F&O liquidity. Spread risk on grid orders."},
        {"Rank":47, "Ticker":"PNB.NS",        "Company":"Punjab National Bank",     "Sector":"PSU Banking",          "MCap":"₹1.3L Cr","Ann Vol":"40%","Beta":"1.6","Grade":"C","Notes":"PSU bank with NPA history. High vol, high beta — very high risk grid. Expert use only."},
        {"Rank":48, "Ticker":"BANKBARODA.NS", "Company":"Bank of Baroda",           "Sector":"PSU Banking",          "MCap":"₹1.3L Cr","Ann Vol":"36%","Beta":"1.4","Grade":"C","Notes":"Improved PSU bank. Better than PNB but still high vol. Use minimal lot size."},
        {"Rank":49, "Ticker":"SAIL.NS",       "Company":"SAIL",                     "Sector":"PSU Steel",            "MCap":"₹0.5L Cr","Ann Vol":"42%","Beta":"1.5","Grade":"C","Notes":"PSU steel — government ownership prevents bankruptcy but high vol. 3%+ spacing required."},
        {"Rank":50, "Ticker":"NIFTYBEES.NS",  "Company":"Nippon Nifty BeES ETF",    "Sector":"ETF — Nifty 50",       "MCap":"₹25,000 Cr","Ann Vol":"15%","Beta":"1.0","Grade":"A","Notes":"Best risk-adjusted grid vehicle. Tracks Nifty 50. No single-stock risk. Start here."},
    ]

    df_uni = pd.DataFrame(UNIVERSE)

    # Filter by grade
    grade_filter = st.selectbox("Filter by Grade", ["All", "A — Best", "B — Good", "C — Medium"])
    if grade_filter == "A — Best":
        df_uni = df_uni[df_uni["Grade"] == "A"]
    elif grade_filter == "B — Good":
        df_uni = df_uni[df_uni["Grade"] == "B"]
    elif grade_filter == "C — Medium":
        df_uni = df_uni[df_uni["Grade"] == "C"]

    sector_filter = st.selectbox("Filter by Sector", ["All"] + sorted(df_uni["Sector"].unique().tolist()))
    if sector_filter != "All":
        df_uni = df_uni[df_uni["Sector"] == sector_filter]

    def color_grade(val):
        if val == "A": return "color: #00C176; font-weight: bold"
        if val == "B": return "color: #F6AD55; font-weight: bold"
        if val == "C": return "color: #FC8181; font-weight: bold"
        return ""

    styled_uni = df_uni.style.map(color_grade, subset=["Grade"])
    st.dataframe(styled_uni, width='stretch', hide_index=True)

    st.divider()
    col1, col2, col3 = st.columns(3)
    a_count = len([x for x in UNIVERSE if x["Grade"] == "A"])
    b_count = len([x for x in UNIVERSE if x["Grade"] == "B"])
    c_count = len([x for x in UNIVERSE if x["Grade"] == "C"])
    col1.metric("🟢 Grade A Stocks", a_count, "Best for grid trading")
    col2.metric("🟡 Grade B Stocks", b_count, "Good with adjustments")
    col3.metric("🟠 Grade C Stocks", c_count, "Expert use only")

    st.subheader("Key India-Specific Considerations")
    col_a, col_b = st.columns(2)
    with col_a:
        st.info("""
**NSE Circuit Filters**
- 5% / 10% / 20% daily circuit limits apply to most stocks
- If your deepest grid level is beyond the circuit %, orders may not fill
- Check the circuit limit in NSE's online circuit filter list before activating

**T+1 Settlement**
- NSE settled to T+1 in Jan 2023
- Grid buy fills settle next trading day
- Ensure sufficient margin/cash in account

**F&O Expiry Impact**
- Monthly (last Thursday) and weekly (Nifty/BankNifty) expiries cause volatility spikes
- Avoid activating new grids on expiry days
- Use expiry-week oscillations to your advantage on existing grids
        """)
    with col_b:
        st.info("""
**SEBI Margin Rules**
- SEBI mandates full SPAN + Exposure margin for F&O
- For cash market grids, ensure 100% capital available
- Peak margin penalties apply — maintain buffer

**Taxation (India)**
- STCG (< 12 months): 20% (FY2024+)
- LTCG (> 12 months): 12.5% above ₹1.25L
- STT: 0.1% on each delivery buy/sell transaction
- Include tax drag in your TP calculation

**Best Grid Timing on NSE**
- Avoid first 15 min (9:15–9:30 AM) — price discovery phase
- Best entry: 10:00 AM–12:00 PM IST (stable price action)
- Avoid last 30 min (3:00–3:30 PM) — intraday unwinding
        """)


# ══════════════════════════════════════════════
# TAB 5 — SCREENER
# ══════════════════════════════════════════════
with tab5:
    st.subheader(f"Grid Suitability Score — {name} ({ticker_sym})")

    grade_icon = {"A": "🟢", "B": "🟡", "C": "🟠", "D": "🔴"}
    g = score_data["grade"][0]
    st.markdown(f"### {grade_icon.get(g,'⚪')} Grade: **{score_data['grade']}**  ({score_data['score']}/{score_data['max']} points)")

    for r in score_data["reasons"]:
        st.markdown(f"- {r}")

    st.divider()
    st.subheader("📊 Technical Snapshot")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("RSI-14",        f"{metrics['rsi']:.1f}", "Neutral: 35–65")
    c2.metric("Ann. Vol",      f"{metrics['ann_vol']:.1f}%", "Ideal: 15–35%")
    c3.metric("ATR-14 (₹)",   f"₹{metrics['atr14']:,.2f}", "→ Spacing guide")
    c4.metric("Sharpe Ratio",  f"{metrics['sharpe']:.2f}", ">1.0 preferred")

    if metrics.get("sma50") and metrics.get("last"):
        dist = (metrics["last"] / metrics["sma50"] - 1) * 100
        st.metric("Price vs 50-SMA", f"{dist:+.1f}%", "Ideal: within ±5%")


# ══════════════════════════════════════════════
# TAB 6 — RISK ANALYSIS
# ══════════════════════════════════════════════
with tab6:
    st.subheader("Risk Analysis & Stress Test (₹)")

    scenarios = [
        ("Strong Rally",    entry_px * 1.04,  "Price up 4%"),
        ("Flat",            entry_px,          "At entry"),
        ("Mild Dip",        entry_px * (1 - grid_spacing/100 * 2), "2 levels triggered"),
        ("Mid Drawdown",    entry_px * (1 - grid_spacing/100 * (grid_levels//2)), f"{grid_levels//2} levels triggered"),
        ("Full Grid Fill",  entry_px * (1 - grid_spacing/100 * (grid_levels-1)), "All levels triggered"),
        ("Ruin Level",      entry_px * (1 - max_drawdown/100), "Max drawdown hit"),
    ]

    rows_ = []
    for name_, px_, desc_ in scenarios:
        triggered_ = grid[grid["Entry (₹)"] >= px_]
        n_trig = len(triggered_)
        if n_trig == 0:
            pnl_, cap_ = 0.0, 0.0
        else:
            cum_sh_ = triggered_["Shares"].sum()
            avg_e_  = triggered_["Cum. Cost"].iloc[-1] / cum_sh_
            pnl_    = (px_ - avg_e_) * cum_sh_
            cap_    = triggered_["Cum. Cost"].iloc[-1]
        rows_.append({
            "Scenario": name_,
            "Price (₹)": f"₹{px_:,.2f}",
            "Levels Hit": f"{n_trig}/{grid_levels}",
            "Capital Used (₹)": f"₹{cap_:,.0f}",
            "P&L (₹)": f"{'+'if pnl_>=0 else ''}₹{pnl_:,.0f}",
            "Note": desc_
        })

    sc_df = pd.DataFrame(rows_)
    st.dataframe(sc_df, width='stretch', hide_index=True)

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Expected Value Calculator")
        win_rate = st.slider("Assumed win rate (%)", 30, 80, 55, key="wr")
        avg_win  = total_tp
        avg_loss = abs((entry_px*(1-max_drawdown/100) - last_row["Avg Entry"]) * last_row["Shares"] * grid_levels)
        ev = (win_rate/100) * avg_win - (1 - win_rate/100) * avg_loss
        st.metric("Expected Value per Cycle (₹)", f"{'+'if ev>=0 else ''}₹{ev:,.0f}",
                  f"Win: +₹{avg_win:,.0f}  |  Loss: -₹{avg_loss:,.0f}")
        if ev > 0:
            st.success(f"✅ Positive EV at {win_rate}% win rate")
        else:
            st.error(f"❌ Negative EV — raise win rate or reduce multiplier")

    with col2:
        st.subheader("India-Specific Risk Checks")
        checks = []
        if total_cap / account_size > 0.3:
            checks.append("🔴 Capital > 30% of account — reduce base lot")
        if multiplier > 2.5:
            checks.append("🔴 Multiplier > 2.5× — exponential risk")
        if metrics["ann_vol"] > 40:
            checks.append("🟠 High vol (>40%) — use 3% spacing minimum")
        circuit_max = abs(grid["% from Entry"].iloc[-1])
        if circuit_max >= 20:
            checks.append("🔴 Grid depth ≥20% — NSE circuit filter risk")
        elif circuit_max >= 10:
            checks.append("🟠 Grid depth ≥10% — check NSE circuit limit")
        if metrics["rsi"] > 70:
            checks.append("🟠 RSI overbought >70 — poor grid entry timing")
        if score_data["score"] < 4:
            checks.append(f"🔴 Low grid score ({score_data['score']}/8) — consider different stock")
        if not checks:
            st.success("✅ Configuration looks reasonable. Paper trade first.")
        for c in checks:
            st.warning(c)

        st.info("""
**India Tax Impact on TP**
- Add 20% STCG + 0.1% STT (×2) to your cost
- Effective TP should be TP% + ~0.2% for tax
- Example: 2.5% TP → effective 2.7% gross needed
        """)

st.divider()
st.caption("⚠️ Disclaimer: This dashboard is for educational purposes only. Not SEBI-registered investment advice. Martingale strategies carry significant capital loss risk. Consult a SEBI-registered advisor before trading.")
