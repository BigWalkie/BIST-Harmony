"""
Harmony3 Secici — Haftada 2-3 Saglam BIST 100 Hissesi Tarama Modulu
Mevcut Harmony2 ve harmony3_backtest_risk.py dosyalarina dokunmaz.
GitHub'da BIST-Harmony reposuna `pages/harmony3_secici.py` olarak ekleyin.

Kurulum:
    pip install streamlit yfinance pandas numpy
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

try:
    import yfinance as yf
except ImportError:
    yf = None


DEFAULT_BIST = [
    "AEFES", "AGHOL", "AGROT", "AKBNK", "AKCNS", "AKFGY", "AKFYE", "AKSA",
    "AKSEN", "ALARK", "ALBRK", "ALFAS", "ANSGR", "ARCLK", "ASELS", "ASTOR",
    "BERA", "BFREN", "BIMAS", "BIOEN", "BRSAN", "BRYAT", "BSOKE", "BTCIM",
    "CANTE", "CCOLA", "CIMSA", "CWENE", "DOAS", "DOHOL", "ECILC", "ECZYT",
    "EGEEN", "EKGYO", "ENERY", "ENJSA", "ENKAI", "EREGL", "EUPWR", "EUREN",
    "FROTO", "GARAN", "GESAN", "GUBRF", "HALKB", "HEKTS", "ISCTR", "ISGYO",
    "ISMEN", "IZENR", "KAYSE", "KCAER", "KCHOL", "KMPUR", "KONTR", "KONYA",
    "KOZAA", "KOZAL", "KRDMD", "LMKDC", "MAVI", "MGROS", "MIATK", "MPARK",
    "OBAMS", "ODAS", "OTKAR", "OYAKC", "PASEU", "PETKM", "PGSUS", "QUAGR",
    "REEDR", "SAHOL", "SASA", "SDTTR", "SISE", "SKBNK", "SMRTG", "SOKM",
    "TABGD", "TAVHL", "TCELL", "THYAO", "TKFEN", "TOASO", "TSKB", "TTKOM",
    "TTRAK", "TUKAS", "TUPRS", "TURSG", "ULKER", "VAKBN", "VESBE", "VESTL",
    "YEOTK", "YKBNK", "ZOREN",
]


def to_is(sym: str) -> str:
    s = sym.strip().upper()
    if s in ("XU100", "XU100.IS"):
        return "XU100.IS"
    return s if s.endswith(".IS") else f"{s}.IS"


@st.cache_data(ttl=1800, show_spinner=False)
def download_batch(symbols: list[str], period: str = "3y") -> dict[str, pd.DataFrame]:
    if yf is None:
        raise RuntimeError("yfinance kurulu degil. `pip install yfinance` calistirin.")
    tickers = list(dict.fromkeys([to_is(s) for s in symbols]))
    raw = yf.download(
        tickers,
        period=period,
        interval="1d",
        auto_adjust=False,
        group_by="ticker",
        threads=True,
        progress=False,
    )
    out: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return out

    if len(tickers) == 1:
        t = tickers[0]
        df = raw.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        out[t] = df[cols].dropna().copy()
        return out

    top_cols = set(raw.columns.get_level_values(0))
    for t in tickers:
        if t in top_cols:
            df = raw[t].copy()
            cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
            df = df[cols].dropna()
            if len(df) >= 80:
                out[t] = df
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fundamentals(symbol: str) -> tuple[float | None, float | None]:
    if yf is None:
        return None, None
    try:
        info = yf.Ticker(to_is(symbol)).info or {}
        pe = info.get("trailingPE")
        pb = info.get("priceToBook")
        pe_val = float(pe) if pe is not None and np.isfinite(pe) else None
        pb_val = float(pb) if pb is not None and np.isfinite(pb) else None
        return pe_val, pb_val
    except Exception:
        return None, None


def calc_atr(df: pd.DataFrame, period: int = 10) -> pd.Series:
    prev_c = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_c).abs(),
            (df["Low"] - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def calc_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)

    prev_c = close.shift(1)
    tr = pd.concat([high - low, (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False).mean().fillna(0.0)


def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta).clip(lower=0.0).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def calc_supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    atr = calc_atr(df, period)
    hl2 = (df["High"] + df["Low"]) / 2.0
    ub = (hl2 + mult * atr).to_numpy(dtype=float)
    lb = (hl2 - mult * atr).to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)
    n = len(df)
    upper = np.zeros(n)
    lower = np.zeros(n)
    direction = np.ones(n, dtype=int)
    st_line = np.zeros(n)

    for i in range(n):
        if i == 0:
            upper[i], lower[i], direction[i], st_line[i] = ub[i], lb[i], 1, lb[i]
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

    return (
        pd.Series(st_line, index=df.index),
        pd.Series(direction, index=df.index),
        atr,
    )


def enrich_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    st_line, st_dir, atr10 = calc_supertrend(out, 10, 3.0)
    out["st_line"] = st_line
    out["st_dir"] = st_dir
    out["atr10"] = atr10
    out["atr14"] = calc_atr(out, 14)
    out["atr_pct"] = (out["atr14"] / out["Close"].replace(0.0, np.nan)) * 100.0
    out["adx14"] = calc_adx(out, 14)
    out["rsi14"] = calc_rsi(out["Close"], 14)
    out["ema50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["ema200"] = out["Close"].ewm(span=200, adjust=False).mean()
    out["vol_ma20"] = out["Volume"].rolling(20).mean()
    out["rvol"] = (out["Volume"] / out["vol_ma20"].replace(0.0, np.nan)).fillna(1.0)
    out["tl_vol_20m"] = (out["Close"] * out["Volume"]).rolling(20).mean() / 1_000_000.0

    # Ichimoku (9, 26, 52)
    h, l, c = out["High"], out["Low"], out["Close"]
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
    span_a = ((tenkan + kijun) / 2.0).shift(26)
    span_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2.0).shift(26)
    fut_a = (tenkan + kijun) / 2.0
    fut_b = (h.rolling(52).max() + l.rolling(52).min()) / 2.0
    kumo_top = pd.concat([span_a, span_b], axis=1).max(axis=1)
    kumo_bot = pd.concat([span_a, span_b], axis=1).min(axis=1)

    ichi_score = (
        (tenkan > kijun).astype(int) * 7
        + (c > kumo_top).astype(int) * 8
        + ((c >= kumo_bot) & (c <= kumo_top)).astype(int) * 3
        + (fut_a > fut_b).astype(int) * 5
        + (c > c.shift(26)).astype(int) * 5
    )

    roll_hi = h.rolling(120, min_periods=30).max()
    roll_lo = l.rolling(120, min_periods=30).min()
    fib_pos = (c - roll_lo) / (roll_hi - roll_lo).replace(0.0, np.nan)
    fib_score = np.where(
        (fib_pos >= 0.236) & (fib_pos <= 0.618),
        16,
        np.where((fib_pos >= 0.15) & (fib_pos <= 0.786), 10, 4),
    )

    st_score = np.where(out["st_dir"] == 1, 25, 0)
    out["h3_score"] = np.round(((st_score + ichi_score + fib_score).clip(0, 70) / 70.0) * 100.0, 1)
    return out


def quick_backtest_pf(
    ind: pd.DataFrame,
    min_score: float = 60.0,
    max_hold: int = 40,
    stop_atr_mult: float = 2.0,
    tp_pct: float = 20.0,
    fee_side: float = 0.002,
) -> tuple[float, float, int]:
    """(profit_factor, win_rate_pct, trade_count) dondurur — t+1 acilis girisli."""
    if len(ind) < 80:
        return 0.0, 0.0, 0
    opens = ind["Open"].to_numpy(dtype=float)
    highs = ind["High"].to_numpy(dtype=float)
    lows = ind["Low"].to_numpy(dtype=float)
    st_dir = ind["st_dir"].to_numpy(dtype=int)
    scores = ind["h3_score"].to_numpy(dtype=float)
    rvols = ind["rvol"].to_numpy(dtype=float)
    atrs = ind["atr10"].to_numpy(dtype=float)

    rets = []
    in_pos = False
    entry_idx = 0
    entry_p = stop_p = tp_p = 0.0

    for i in range(55, len(ind) - 1):
        if not in_pos:
            sig = (st_dir[i] == 1) and (scores[i] >= min_score) and (rvols[i] >= 1.0)
            fresh = sig and (st_dir[i - 1] == -1 or scores[i - 1] < min_score)
            if fresh:
                in_pos = True
                entry_idx = i + 1
                entry_p = opens[entry_idx] * (1.0 + fee_side)
                stop_p = max(0.01, opens[entry_idx] - stop_atr_mult * atrs[i])
                tp_p = opens[entry_idx] * (1.0 + tp_pct / 100.0)
        else:
            if i < entry_idx:
                continue
            held = i - entry_idx + 1
            raw_exit = None
            if lows[i] <= stop_p:
                raw_exit = min(stop_p, opens[i]) if opens[i] < stop_p else stop_p
            elif highs[i] >= tp_p:
                raw_exit = tp_p
            elif st_dir[i] == -1 or held >= max_hold:
                raw_exit = opens[i + 1]
            if raw_exit is not None:
                exit_p = raw_exit * (1.0 - fee_side)
                rets.append((exit_p - entry_p) / entry_p)
                in_pos = False

    if not rets:
        return 0.0, 0.0, 0
    arr = np.array(rets, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) > 0 and abs(losses.sum()) > 0 else 9.99
    wr = float((arr > 0).mean() * 100.0)
    return round(min(pf, 9.99), 2), round(wr, 1), int(len(arr))


def main() -> None:
    st.set_page_config(page_title="Harmony3 Secici · BIST 100", layout="wide")
    st.title("Harmony3 Seçici — BIST 100'den Haftada 2–3 Sağlam Aday")
    st.caption(
        "Likidite (TL), ADX, ATR%, EMA200, XU100 Göreceli Güç (RS) ve 3Y Backtest PF filtresi. "
        "Bilgilendirme amaçlıdır; yatırım tavsiyesi değildir."
    )

    with st.expander("Tarama ve Risk Ayarları", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        min_score = c1.slider("Min. Harmony3 Skoru", 40, 90, 60, 5)
        min_adx = c2.slider("Min. ADX(14)", 10, 35, 20, 1)
        min_rvol = c3.number_input("Min. RVOL (20G)", 0.5, 3.0, 1.05, 0.05)
        min_pf = c4.number_input("Min. 3Y Backtest PF", 0.0, 3.0, 1.20, 0.10)

        c5, c6, c7, c8 = st.columns(4)
        min_tl_vol = c5.number_input("Min. 20G Hacim (Milyon TL)", 10, 2000, 50, 10)
        max_atr_pct = c6.number_input("Maks. ATR% (Oynaklık)", 2.0, 12.0, 6.0, 0.5)
        use_ema200 = c7.checkbox("Fiyat > EMA200 Şartı", value=True)
        add_fund = c8.checkbox("İlk 8'e F/K ve PD/DD Ekle", value=True)

        r1, r2, r3 = st.columns(3)
        portfolio_tl = r1.number_input("Portföy (TL)", 1000.0, 100_000_000.0, 100_000.0, 5_000.0)
        risk_pct = r2.number_input("İşlem Başı Risk (%)", 0.25, 3.0, 1.0, 0.25)
        tickers_txt = r3.text_area(
            f"Taranacak Hisseler ({len(DEFAULT_BIST)} BIST 100)",
            value=", ".join(DEFAULT_BIST),
            height=68,
        )

    if st.button("BIST 100'den Haftanın 2–3 Adayını Tara", type="primary"):
        syms = [s.strip().upper() for s in tickers_txt.replace("\n", ",").split(",") if s.strip()]
        with st.spinner(f"{len(syms)} hisse + XU100 (3Y) taranıyor..."):
            data_map = download_batch(syms + ["XU100"], period="3y")

        xu_df = data_map.get("XU100.IS")
        xu_ret20 = 0.0
        if xu_df is not None and len(xu_df) >= 60:
            xu_ind = enrich_frame(xu_df)
            last_xu = xu_ind.iloc[-1]
            xu_ret20 = float(((xu_ind["Close"].iloc[-1] / xu_ind["Close"].iloc[-21]) - 1.0) * 100.0)
            xu_regime_ok = bool(last_xu["Close"] >= last_xu["ema50"] and last_xu["st_dir"] == 1)
            if xu_regime_ok:
                st.success(
                    f"Endeks Rejimi Olumlu — XU100: {last_xu['Close']:,.0f} | "
                    f"20G: %{xu_ret20:+.2f} | ST AL & EMA50 üstü"
                )
            else:
                st.warning(
                    f"Endeks Rejimi Temkinli — XU100: {last_xu['Close']:,.0f} | "
                    f"20G: %{xu_ret20:+.2f} | Seçici ol (Skor >= 65 önerilir)."
                )

        rows = []
        near_miss = []
        for s in syms:
            df = data_map.get(to_is(s))
            if df is None or len(df) < 210:
                continue
            ind = enrich_frame(df).dropna(subset=["atr10", "ema200"])
            if len(ind) < 80:
                continue
            last = ind.iloc[-1]
            price = float(last["Close"])
            ret20 = float(((ind["Close"].iloc[-1] / ind["Close"].iloc[-21]) - 1.0) * 100.0)
            rs20 = ret20 - xu_ret20
            pf, wr, n_tr = quick_backtest_pf(ind, min_score=float(min_score))

            # Temel kalite filtreleri
            ok = (
                last["st_dir"] == 1
                and last["h3_score"] >= min_score
                and last["adx14"] >= min_adx
                and last["rvol"] >= min_rvol
                and last["tl_vol_20m"] >= min_tl_vol
                and (1.0 <= last["atr_pct"] <= max_atr_pct)
                and (not use_ema200 or price >= float(last["ema200"]))
                and pf >= min_pf
            )

            stop_p = max(0.01, price - 2.0 * float(last["atr10"]))
            t1_p = price * 1.12
            t2_p = price * 1.20
            risk_sh = max(0.01, price - stop_p)
            lot = int((portfolio_tl * (risk_pct / 100.0)) // risk_sh)
            rr1 = (t1_p - price) / risk_sh

            rank_score = (
                float(last["h3_score"]) * 0.40
                + min(pf, 3.0) * 15.0
                + np.clip(rs20, -10.0, 20.0) * 0.8
                + min(float(last["adx14"]), 40.0) * 0.3
            )

            item = {
                "Hisse": s,
                "Fiyat": round(price, 2),
                "H3 Skor": round(float(last["h3_score"]), 1),
                "3Y PF": pf,
                "Win%": wr,
                "İşlem": n_tr,
                "ADX": round(float(last["adx14"]), 1),
                "RVOL": round(float(last["rvol"]), 2),
                "RS 20G%": round(rs20, 1),
                "ATR%": round(float(last["atr_pct"]), 2),
                "Hacim(MnTL)": round(float(last["tl_vol_20m"]), 0),
                "Stop": round(stop_p, 2),
                "T1 (+%12)": round(t1_p, 2),
                "T2 (+%20)": round(t2_p, 2),
                "R:R(T1)": round(rr1, 2),
                "Lot(%1)": lot,
                "Kalite": round(float(rank_score), 1),
            }

            if ok:
                rows.append(item)
            elif last["st_dir"] == 1 and last["tl_vol_20m"] >= min_tl_vol:
                near_miss.append(item)

        if not rows:
            st.info(
                "Tam filtreden geçen hisse çıkmadı (piyasa zayıfken nakitte kalmak da korumadır). "
                "Aşağıda ST AL verip eşiğe en yakın 5 izleme adayını görebilirsin."
            )
            if near_miss:
                nm_df = pd.DataFrame(near_miss).sort_values("Kalite", ascending=False).head(5).reset_index(drop=True)
                st.subheader("İzleme Listesi (ST AL · Eşiğin Hemen Altında)")
                st.dataframe(nm_df, use_container_width=True, hide_index=True)
            return

        res_df = pd.DataFrame(rows).sort_values("Kalite", ascending=False).reset_index(drop=True)

        if add_fund:
            pes, pbs = [], []
            for idx, r in res_df.iterrows():
                if idx < 8:
                    pe, pb = fetch_fundamentals(r["Hisse"])
                    pes.append(round(pe, 1) if pe is not None else None)
                    pbs.append(round(pb, 2) if pb is not None else None)
                else:
                    pes.append(None)
                    pbs.append(None)
            res_df["F/K"] = pes
            res_df["PD/DD"] = pbs

        top3 = res_df.head(3)
        st.subheader("Haftanın Öne Çıkan İlk 3 Adayı")
        cols = st.columns(len(top3))
        for col, (_, row) in zip(cols, top3.iterrows()):
            with col:
                st.metric(
                    f"{row['Hisse']} (Kalite {row['Kalite']})",
                    f"{row['Fiyat']:.2f} TL",
                    f"PF {row['3Y PF']} · RS %{row['RS 20G%']:+.1f}",
                )
                st.caption(
                    f"Stop: **{row['Stop']}** | T1: **{row['T1 (+%12)']}** | "
                    f"Lot: **{row['Lot(%1)']}** | RVOL: {row['RVOL']}x"
                )

        st.subheader(f"Tüm Filtreleri Geçenler ({len(res_df)} Hisse)")
        st.dataframe(res_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
