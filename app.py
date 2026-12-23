import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="BIST Harmony & Rejim", layout="wide")
st.title("BIST Harmony2 & 3'lü Rejim Tarayıcı")

DEFAULT_LIST = [
    "THYAO", "ASELS", "HALKB", "ENERY", "AHGAZ", "GWIND",
    "RYSAS", "TURSG", "ALTNY", "BIMAS", "GARAN", "AKBNK",
    "TUPRS", "EREGL", "SISE", "KCHOL", "SAHOL", "FROTO"
]

def calc_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / length, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / length, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def calc_adx(df: pd.DataFrame, length: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    up, down = h.diff(), -l.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = tr.ewm(alpha=1 / length, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / length, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / length, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / length, adjust=False).mean()

def calc_supertrend(df: pd.DataFrame, length: int = 10, mult: float = 3.0):
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / length, adjust=False).mean()
    hl2 = (h + l) / 2
    ub, lb = (hl2 + mult * atr).copy(), (hl2 - mult * atr).copy()
    st_dir = pd.Series(1, index=df.index)
    st_val = pd.Series(np.nan, index=df.index)
    for i in range(1, len(df)):
        if ub.iat[i] >= ub.iat[i - 1] and c.iat[i - 1] <= ub.iat[i - 1]:
            ub.iat[i] = ub.iat[i - 1]
        if lb.iat[i] <= lb.iat[i - 1] and c.iat[i - 1] >= lb.iat[i - 1]:
            lb.iat[i] = lb.iat[i - 1]
        if st_dir.iat[i - 1] == -1 and c.iat[i] < lb.iat[i]:
            st_dir.iat[i] = 1
        elif st_dir.iat[i - 1] == 1 and c.iat[i] > ub.iat[i]:
            st_dir.iat[i] = -1
        else:
            st_dir.iat[i] = st_dir.iat[i - 1]
        st_val.iat[i] = lb.iat[i] if st_dir.iat[i] == -1 else ub.iat[i]
    return st_val, st_dir

@st.cache_data(ttl=900)
def analyze(symbol: str):
    sym = symbol.upper().strip().replace(".IS", "")
    df = yf.download(f"{sym}.IS", period="1y", interval="1d", progress=False, auto_adjust=False)
    if df.empty or len(df) < 60:
        return None, None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna().copy()
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    df["RSI"] = calc_rsi(c, 14)
    df["ADX"] = calc_adx(df, 14)
    df["ST"], df["ST_DIR"] = calc_supertrend(df, 10, 3.0)
    df["EMA20"] = c.ewm(span=20, adjust=False).mean()
    df["EMA50"] = c.ewm(span=50, adjust=False).mean()
    df["Tenkan"] = (h.rolling(9).max() + l.rolling(9).min()) / 2
    df["Kijun"] = (h.rolling(26).max() + l.rolling(26).min()) / 2
    df["SpanA"] = (df["Tenkan"] + df["Kijun"]) / 2
    df["SpanB"] = (h.rolling(52).max() + l.rolling(52).min()) / 2

    last = float(c.iloc[-1])
    vol20 = float(v.rolling(20).mean().iloc[-1])
    rvol = float(v.iloc[-1] / vol20) if vol20 > 0 else 0.0
    st_bull = int(df["ST_DIR"].iloc[-1]) == -1
    adx_val = float(df["ADX"].iloc[-1])
    adx_prev = float(df["ADX"].iloc[-2])
    rsi_val = float(df["RSI"].iloc[-1])
    cloud_top = float(max(df["SpanA"].iloc[-1], df["SpanB"].iloc[-1]))
    cloud_bot = float(min(df["SpanA"].iloc[-1], df["SpanB"].iloc[-1]))

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr14 = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])

    score = 0
    score += 25 if st_bull else 0
    score += 10 if last > cloud_top else (5 if last >= cloud_bot else 0)
    score += 5 if df["Tenkan"].iloc[-1] > df["Kijun"].iloc[-1] else 0
    score += 5 if df["SpanA"].iloc[-1] > df["SpanB"].iloc[-1] else 0
    score += 5 if last > float(c.iloc[-27]) else 0
    score += 20 if (df["EMA20"].iloc[-1] > df["EMA50"].iloc[-1] and last > df["EMA20"].iloc[-1]) else 0
    score += 15 if rvol >= 1.5 else (10 if rvol >= 1.2 else 0)
    score += 15 if (45 <= rsi_val <= 68 or (rsi_val < 38 and adx_val <= adx_prev)) else 0
    score = min(score, 100)

    if st_bull and df["EMA20"].iloc[-1] > df["EMA50"].iloc[-1] and last > df["EMA20"].iloc[-1]:
        rejim = "TREND DEVAM"
    elif rsi_val < 40 and adx_val <= adx_prev:
        rejim = "DİP İZLE"
    else:
        rejim = "NÖTR / BEKLE"

    sl = last - atr14 * 1.4
    tp1 = last + (last - sl) * 1.5
    tp2 = last + (last - sl) * 2.5

    info = {
        "Hisse": sym, "Fiyat": round(last, 2), "Skor": score, "Rejim": rejim,
        "SuperTrend": "AL" if st_bull else "SAT", "RSI": round(rsi_val, 1),
        "ADX": round(adx_val, 1), "RVOL": round(rvol, 2),
        "SL": round(sl, 2), "TP1": round(tp1, 2), "TP2": round(tp2, 2),
    }
    return df, info

tab1, tab2 = st.tabs(["Tek Hisse Analiz", "Hızlı Tarama"])

with tab1:
    sym_in = st.text_input("BIST Hisse Kodu", value="HALKB").upper().strip()
    if st.button("Analiz Et", type="primary") or sym_in:
        with st.spinner("Canlı veri çekiliyor..."):
            df, info = analyze(sym_in)
        if not info:
            st.error("Veri alınamadı. Hisse kodunu kontrol et (örn: THYAO, ENERY, HALKB).")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Skor", f"{info['Skor']}/100", info["Rejim"])
            c2.metric("Fiyat", f"{info['Fiyat']} TL", f"RVOL {info['RVOL']}x")
            c3.metric("Stop (ATR)", f"{info['SL']} TL", info["SuperTrend"])
            c4.metric("TP1 / TP2", f"{info['TP1']} / {info['TP2']} TL", f"RSI {info['RSI']}")

            view = df.tail(90)
            fig = go.Figure()
            fig.add_trace(go.Candlestick(
                x=view.index, open=view["Open"], high=view["High"],
                low=view["Low"], close=view["Close"], name=info["Hisse"]
            ))
            fig.add_trace(go.Scatter(x=view.index, y=view["ST"], mode="lines", name="SuperTrend", line=dict(color="orange", width=2)))
            fig.add_trace(go.Scatter(x=view.index, y=view["EMA20"], mode="lines", name="EMA 20", line=dict(color="royalblue", width=1.2)))
            fig.add_hline(y=info["SL"], line_dash="dash", line_color="red", annotation_text=f"SL {info['SL']}")
            fig.add_hline(y=info["TP1"], line_dash="dash", line_color="green", annotation_text=f"TP1 {info['TP1']}")
            fig.update_layout(height=480, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)

with tab2:
    tickers_txt = st.text_area("Taranacak Hisseler (virgülle)", ", ".join(DEFAULT_LIST))
    if st.button("Listeyi Tara"):
        syms = [s.strip().upper() for s in tickers_txt.split(",") if s.strip()]
        rows = []
        bar = st.progress(0)
        for i, s in enumerate(syms):
            _, inf = analyze(s)
            if inf:
                rows.append(inf)
            bar.progress((i + 1) / len(syms))
        if rows:
            res = pd.DataFrame(rows).sort_values("Skor", ascending=False)
            st.dataframe(res, use_container_width=True, hide_index=True)

st.caption("Bilgilendirme amaçlıdır; yatırım tavsiyesi değildir.")
