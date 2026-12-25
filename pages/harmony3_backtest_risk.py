"""
Harmony3 — 1G + 4S Karar Destek, Basit Risk/R:R ve BIST Backtest Modulu
Not: Harmony2'yi degistirmez; Streamlit projenize ayri bir sekme/dosya olarak
dogrudan ekleyebilirsiniz.

Kurulum:
    pip install streamlit yfinance pandas numpy

Calistirma:
    streamlit run harmony3_backtest_risk.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

try:
    import yfinance as yf
except ImportError:
    yf = None


# ---------------------------------------------------------------------------
# 1. VERI CEKME (BIST .IS destekli, MultiIndex uyumlu)
# ---------------------------------------------------------------------------
def normalize_symbol(symbol: str) -> str:
    s = symbol.strip().upper()
    if s in ("XU100", "XU100.IS"):
        return "XU100.IS"
    if not s.endswith(".IS") and s.isalpha() and len(s) <= 6:
        return f"{s}.IS"
    return s


@st.cache_data(ttl=1800, show_spinner=False)
def load_ohlcv(symbol: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    if yf is None:
        raise RuntimeError("yfinance kurulu degil. `pip install yfinance` calistirin.")
    ticker = normalize_symbol(symbol)
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=False, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[cols].dropna().copy()
    return df


# ---------------------------------------------------------------------------
# 2. TEKNIK GOSTERGELER (Look-ahead bias yok)
# ---------------------------------------------------------------------------
def calc_atr(df: pd.DataFrame, period: int = 10) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def calc_supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> pd.DataFrame:
    atr = calc_atr(df, period)
    hl2 = (df["High"] + df["Low"]) / 2.0
    upper_basic = hl2 + mult * atr
    lower_basic = hl2 - mult * atr

    n = len(df)
    upper = np.zeros(n)
    lower = np.zeros(n)
    direction = np.ones(n, dtype=int)  # 1 = AL, -1 = SAT
    st_line = np.zeros(n)

    close = df["Close"].to_numpy(dtype=float)
    ub = upper_basic.to_numpy(dtype=float)
    lb = lower_basic.to_numpy(dtype=float)

    for i in range(n):
        if i == 0:
            upper[i] = ub[i]
            lower[i] = lb[i]
            direction[i] = 1
            st_line[i] = lower[i]
            continue

        upper[i] = ub[i] if (ub[i] < upper[i - 1] or close[i - 1] > upper[i - 1]) else upper[i - 1]
        lower[i] = lb[i] if (lb[i] > lower[i - 1] or close[i - 1] < lower[i - 1]) else lower[i - 1]

        if direction[i - 1] == -1 and close[i] > upper[i - 1]:
            direction[i] = 1
        elif direction[i - 1] == 1 and close[i] < lower[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]

        st_line[i] = lower[i] if direction[i] == 1 else upper[i]

    out = pd.DataFrame(index=df.index)
    out["st_line"] = st_line
    out["st_dir"] = direction  # 1 = AL, -1 = SAT
    out["atr"] = atr
    return out


def calc_ichimoku(df: pd.DataFrame, tenkan_p: int = 9, kijun_p: int = 26, span_b_p: int = 52) -> pd.DataFrame:
    high, low, close = df["High"], df["Low"], df["Close"]
    tenkan = (high.rolling(tenkan_p).max() + low.rolling(tenkan_p).min()) / 2.0
    kijun = (high.rolling(kijun_p).max() + low.rolling(kijun_p).min()) / 2.0
    span_a_now = ((tenkan + kijun) / 2.0).shift(kijun_p)
    span_b_now = ((high.rolling(span_b_p).max() + low.rolling(span_b_p).min()) / 2.0).shift(kijun_p)
    fut_a = (tenkan + kijun) / 2.0
    fut_b = (high.rolling(span_b_p).max() + low.rolling(span_b_p).min()) / 2.0

    # Look-ahead olmadan Chikou kontrolu: mevcut kapanis vs 26 bar onceki kapanis
    chikou_ok = close > close.shift(kijun_p)
    kumo_top = pd.concat([span_a_now, span_b_now], axis=1).max(axis=1)
    kumo_bot = pd.concat([span_a_now, span_b_now], axis=1).min(axis=1)

    out = pd.DataFrame(index=df.index)
    out["tenkan"] = tenkan
    out["kijun"] = kijun
    out["kumo_top"] = kumo_top
    out["kumo_bot"] = kumo_bot
    out["tk_ok"] = (tenkan > kijun).astype(int)
    out["above_kumo"] = (close > kumo_top).astype(int)
    out["in_kumo"] = ((close >= kumo_bot) & (close <= kumo_top)).astype(int)
    out["fut_green"] = (fut_a > fut_b).astype(int)
    out["chikou_ok"] = chikou_ok.astype(int)
    return out


def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def build_indicator_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    st_df = calc_supertrend(out, 10, 3.0)
    ichi_df = calc_ichimoku(out, 9, 26, 52)
    out = pd.concat([out, st_df, ichi_df], axis=1)
    out["rsi14"] = calc_rsi(out["Close"], 14)
    out["vol_ma20"] = out["Volume"].rolling(20).mean()
    out["rvol"] = (out["Volume"] / out["vol_ma20"].replace(0.0, np.nan)).fillna(1.0)

    # Backtest icin hizli ve look-ahead'siz Harmony3 Trend Skoru (0-70 bandi + Fib)
    # SuperTrend (25) + Ichimoku (25) + Momentum/RVOL bonus (20) = 70 + 30 (Harmonik tarama ayri eklenir)
    st_score = np.where(out["st_dir"] == 1, 25, 0)
    ichi_score = (
        out["tk_ok"] * 7
        + out["above_kumo"] * 8
        + out["in_kumo"] * 3
        + out["fut_green"] * 5
        + out["chikou_ok"] * 5
    )

    # 120 barlik Fib konumu (0 = dip, 1 = zirve)
    roll_hi = out["High"].rolling(120, min_periods=30).max()
    roll_lo = out["Low"].rolling(120, min_periods=30).min()
    fib_pos = (out["Close"] - roll_lo) / (roll_hi - roll_lo).replace(0.0, np.nan)
    fib_score = np.where(
        (fib_pos >= 0.236) & (fib_pos <= 0.618),
        16,
        np.where((fib_pos >= 0.15) & (fib_pos <= 0.786), 10, 4),
    )

    # Yorumlanabilir Harmony3 Core Puan (XABCD haric 0-70 -> 0-100 normalize opsiyonu)
    out["h3_core_score"] = (st_score + ichi_score + fib_score).clip(0, 70)
    out["h3_score_norm"] = np.round((out["h3_core_score"] / 70.0) * 100.0, 1)
    return out


# ---------------------------------------------------------------------------
# 3. BASIT RISK / R:R VE POZISYON BOYUTLANDIRMA HESABI
# ---------------------------------------------------------------------------
def calc_risk_plan(
    portfolio_tl: float,
    risk_pct: float,
    entry_price: float,
    stop_price: float,
    target1: float,
    target2: float | None = None,
) -> dict:
    if entry_price <= 0 or stop_price <= 0 or stop_price >= entry_price:
        return {"error": "Stop fiyati giris fiyatindan kucuk ve pozitif olmalidir."}

    risk_budget_tl = portfolio_tl * (risk_pct / 100.0)
    risk_per_share = entry_price - stop_price
    lot = int(risk_budget_tl // risk_per_share)
    pos_value = lot * entry_price
    pos_pct = (pos_value / portfolio_tl) * 100.0 if portfolio_tl > 0 else 0.0

    rr1 = (target1 - entry_price) / risk_per_share if target1 > entry_price else 0.0
    rr2 = (
        (target2 - entry_price) / risk_per_share
        if (target2 is not None and target2 > entry_price)
        else None
    )

    max_loss_real = lot * risk_per_share
    t1_profit = lot * max(0.0, target1 - entry_price)
    t2_profit = lot * max(0.0, target2 - entry_price) if target2 is not None else None

    if rr1 >= 2.0:
        verdict = "Uygun (R:R >= 2.0)"
    elif rr1 >= 1.5:
        verdict = "Kabul Edilebilir (1.5 <= R:R < 2.0)"
    else:
        verdict = "Zayif Risk/Getiri (R:R < 1.5)"

    return {
        "risk_budget_tl": risk_budget_tl,
        "risk_per_share": risk_per_share,
        "stop_pct": (risk_per_share / entry_price) * 100.0,
        "lot": lot,
        "pos_value": pos_value,
        "pos_pct": pos_pct,
        "max_loss_real": max_loss_real,
        "rr1": rr1,
        "rr2": rr2,
        "t1_profit": t1_profit,
        "t2_profit": t2_profit,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# 4. BIST BACKTEST MOTORU (t+1 Acilis Girisli + Komisyon/Kayma Dahil)
# ---------------------------------------------------------------------------
def run_backtest(
    df: pd.DataFrame,
    min_score: float = 60.0,
    min_rvol: float = 1.0,
    max_hold_days: int = 20,
    stop_atr_mult: float = 2.0,
    take_profit_pct: float = 12.0,
    fee_pct_side: float = 0.20,  # %0.2 alis + %0.2 satis (komisyon + kayma)
    exit_on_st_sell: bool = True,
) -> tuple[pd.DataFrame, dict]:
    ind = build_indicator_frame(df).dropna(subset=["atr"]).copy()
    if len(ind) < 80:
        return pd.DataFrame(), {"error": "Backtest icin en az 80 islem gunu verisi gerekli."}

    trades = []
    equity = [1.0]
    in_pos = False
    entry_price = 0.0
    stop_price = 0.0
    tp_price = 0.0
    entry_date = None
    entry_idx = 0
    fee = fee_pct_side / 100.0

    dates = ind.index
    opens = ind["Open"].to_numpy(dtype=float)
    highs = ind["High"].to_numpy(dtype=float)
    lows = ind["Low"].to_numpy(dtype=float)
    closes = ind["Close"].to_numpy(dtype=float)
    st_dir = ind["st_dir"].to_numpy(dtype=int)
    scores = ind["h3_score_norm"].to_numpy(dtype=float)
    rvols = ind["rvol"].to_numpy(dtype=float)
    atrs = ind["atr"].to_numpy(dtype=float)

    for i in range(55, len(ind) - 1):
        if not in_pos:
            # Giris sinyali t kapanisinda olusur -> t+1 acilisindan alinir (look-ahead yok)
            prev_flip_or_strong = (st_dir[i] == 1) and (scores[i] >= min_score) and (rvols[i] >= min_rvol)
            fresh_signal = prev_flip_or_strong and (
                st_dir[i - 1] == -1 or scores[i - 1] < min_score
            )
            if fresh_signal:
                in_pos = True
                entry_idx = i + 1
                entry_date = dates[entry_idx]
                entry_price = opens[entry_idx] * (1.0 + fee)
                stop_price = max(0.01, opens[entry_idx] - stop_atr_mult * atrs[i])
                tp_price = opens[entry_idx] * (1.0 + take_profit_pct / 100.0)
        else:
            if i < entry_idx:
                continue
            held = i - entry_idx + 1
            exit_reason = None
            raw_exit = None

            # Ayni barda once stop kontrolu (muhafazakar varsayim)
            if lows[i] <= stop_price:
                raw_exit = min(stop_price, opens[i]) if opens[i] < stop_price else stop_price
                exit_reason = "Stop"
            elif highs[i] >= tp_price:
                raw_exit = tp_price
                exit_reason = "Hedef (TP)"
            elif exit_on_st_sell and st_dir[i] == -1:
                raw_exit = opens[i + 1]
                exit_reason = "ST SAT"
            elif held >= max_hold_days:
                raw_exit = opens[i + 1]
                exit_reason = f"Sure ({max_hold_days}G)"

            if exit_reason is not None and raw_exit is not None:
                exit_price = raw_exit * (1.0 - fee)
                ret = (exit_price - entry_price) / entry_price
                trades.append(
                    {
                        "Giris Tarihi": entry_date.strftime("%Y-%m-%d"),
                        "Cikis Tarihi": dates[i].strftime("%Y-%m-%d"),
                        "Gun": held,
                        "Giris": round(entry_price, 2),
                        "Cikis": round(exit_price, 2),
                        "Getiri %": round(ret * 100.0, 2),
                        "Neden": exit_reason,
                    }
                )
                equity.append(equity[-1] * (1.0 + ret))
                in_pos = False

    trades_df = pd.DataFrame(trades)
    bh_ret = ((closes[-1] - closes[55]) / closes[55]) * 100.0

    if trades_df.empty:
        return trades_df, {
            "trades": 0,
            "win_rate": 0.0,
            "avg_ret": 0.0,
            "total_ret": 0.0,
            "profit_factor": 0.0,
            "max_dd": 0.0,
            "buy_hold_ret": round(bh_ret, 2),
        }

    rets = trades_df["Getiri %"].to_numpy(dtype=float) / 100.0
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    eq = np.array(equity, dtype=float)
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak

    pf = (wins.sum() / abs(losses.sum())) if len(losses) > 0 and abs(losses.sum()) > 0 else float("inf")
    stats = {
        "trades": int(len(trades_df)),
        "win_rate": round(float((rets > 0).mean() * 100.0), 1),
        "avg_ret": round(float(rets.mean() * 100.0), 2),
        "total_ret": round(float((eq[-1] - 1.0) * 100.0), 2),
        "profit_factor": round(float(pf), 2) if np.isfinite(pf) else 99.9,
        "max_dd": round(float(dd.min() * 100.0), 2),
        "buy_hold_ret": round(float(bh_ret), 2),
    }
    return trades_df, stats


# ---------------------------------------------------------------------------
# 5. STREAMLIT ARAYUZU
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Harmony3 · Backtest + Risk/R:R", layout="wide")
    st.title("Harmony3 — Risk/R:R + BIST Backtest")
    st.caption("Harmony2'den bagimsizdir. Yalnizca bilgilendirme amaclidir; yatirim tavsiyesi degildir.")

    tab_risk, tab_bt = st.tabs(["Basit Risk / R:R Hesabi", "BIST Backtest Dogrulama"])

    with tab_risk:
        c1, c2, c3 = st.columns(3)
        portfolio_tl = c1.number_input("Toplam Portfoy (TL)", min_value=1000.0, value=100000.0, step=5000.0)
        risk_pct = c2.number_input("Islem Basi Risk (%)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
        entry_price = c3.number_input("Giris Fiyati (TL)", min_value=0.01, value=148.20, step=0.10)

        c4, c5, c6 = st.columns(3)
        stop_price = c4.number_input("Stop-Loss (TL)", min_value=0.01, value=137.50, step=0.10)
        target1 = c5.number_input("Hedef 1 / T1 (TL)", min_value=0.01, value=164.50, step=0.10)
        target2 = c6.number_input("Hedef 2 / T2 (TL)", min_value=0.01, value=180.85, step=0.10)

        plan = calc_risk_plan(portfolio_tl, risk_pct, entry_price, stop_price, target1, target2)
        if "error" in plan:
            st.error(plan["error"])
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Onerilen Lot", f"{plan['lot']:,}".replace(",", "."))
            m2.metric("Pozisyon Tutari", f"{plan['pos_value']:,.0f} TL".replace(",", "."), f"%{plan['pos_pct']:.1f} portfoy")
            m3.metric("Maks. Zarar", f"{plan['max_loss_real']:,.0f} TL".replace(",", "."), f"-{plan['stop_pct']:.2f}% stop")
            rr2_txt = f"T2: {plan['rr2']:.2f}R" if plan["rr2"] is not None else ""
            m4.metric("R:R (Hedef 1)", f"{plan['rr1']:.2f}R", rr2_txt)
            st.info(
                f"Karar: **{plan['verdict']}** | T1 Potansiyel Kar: "
                f"**{plan['t1_profit']:,.0f} TL** | T2 Potansiyel Kar: **{plan['t2_profit']:,.0f} TL**".replace(",", ".")
            )

    with tab_bt:
        b1, b2, b3, b4 = st.columns(4)
        symbol = b1.text_input("BIST Hissesi", value="ECZYT")
        period = b2.selectbox("Tarih Araligi", ["1y", "2y", "3y"], index=1)
        min_score = b3.slider("Min. Harmony3 Skoru", 30, 95, 60, 5)
        min_rvol = b4.number_input("Min. RVOL (20G)", min_value=0.5, max_value=3.0, value=1.0, step=0.1)

        p1, p2, p3, p4 = st.columns(4)
        max_hold_days = p1.number_input("Maks. Tutma (Gun)", min_value=5, max_value=90, value=20, step=5)
        stop_atr_mult = p2.number_input("ATR Stop Carpani", min_value=1.0, max_value=4.0, value=2.0, step=0.5)
        take_profit_pct = p3.number_input("Kar Al Hedefi (%)", min_value=3.0, max_value=50.0, value=12.0, step=1.0)
        fee_pct_side = p4.number_input("Komisyon+Kayma % (Tek Yon)", min_value=0.0, max_value=1.0, value=0.20, step=0.05)

        if st.button("Backtest Calistir", type="primary"):
            with st.spinner(f"{symbol.upper()} verisi cekiliyor..."):
                df = load_ohlcv(symbol, period=period, interval="1d")
            if df.empty:
                st.error("Veri alinamadi. Sembolu kontrol edin (orn: ECZYT, THYAO, ALBRK).")
            else:
                trades_df, stats = run_backtest(
                    df,
                    min_score=min_score,
                    min_rvol=min_rvol,
                    max_hold_days=int(max_hold_days),
                    stop_atr_mult=stop_atr_mult,
                    take_profit_pct=take_profit_pct,
                    fee_pct_side=fee_pct_side,
                )
                if "error" in stats:
                    st.error(stats["error"])
                else:
                    s1, s2, s3, s4, s5, s6 = st.columns(6)
                    s1.metric("Islem", stats["trades"])
                    s2.metric("Win Rate", f"%{stats['win_rate']:.1f}")
                    s3.metric("Ort. Getiri", f"%{stats['avg_ret']:.2f}")
                    s4.metric("Toplam Getiri", f"%{stats['total_ret']:.2f}", f"Al-Tut %{stats['buy_hold_ret']:.2f}")
                    s5.metric("Profit Factor", f"{stats['profit_factor']:.2f}")
                    s6.metric("Maks. Dusus", f"%{stats['max_dd']:.2f}")
                    if not trades_df.empty:
                        st.dataframe(trades_df, use_container_width=True, hide_index=True)
                    else:
                        st.warning("Secilen esiklerle kapanmis islem olusmadi. Skoru veya RVOL esigini dusurebilirsiniz.")


if __name__ == "__main__":
    main()
