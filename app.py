import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="BIST 100 3'lü Rejim v2", layout="wide")
st.title("BIST 100 — 3'lü Rejim Tarayıcı v2 [Optimize]")

BIST100_LIST = [
    "AEFES", "AGHOL", "AHGAZ", "AKBNK", "AKCNS", "AKFYE", "AKSA", "AKSEN",
    "ALARK", "ALBRK", "ALTNY", "ANHYT", "ANSGR", "ARCLK", "ASELS", "ASTOR",
    "AYGAZ", "BERA", "BIMAS", "BINHO", "BRSAN", "BRYAT", "BTCIM", "CANTE",
    "CCOLA", "CIMSA", "CVKMD", "CWENE", "DOAS", "DOHOL", "ECILC", "ECZYT",
    "EGEEN", "EGGUB", "EKGYO", "ENERY", "ENJSA", "ENKAI", "ENTRA", "EREGL",
    "EUREN", "FENER", "FROTO", "GARAN", "GLRMK", "GLYHO", "GUBRF", "GWIND",
    "HALKB", "HEKTS", "ISCTR", "ISDMR", "ISGYO", "ISMEN", "KCAER", "KCHOL",
    "KLSER", "KONTR", "KORDS", "KRDMD", "LMKDC", "MAGEN", "MAVI", "MGROS",
    "MIATK", "MPARK", "ODAS", "OTKAR", "OYAKC", "PETKM", "PGSUS", "QUAGR",
    "REEDR", "RYSAS", "SAHOL", "SASA", "SDTTR", "SELEC", "SISE", "SKBNK",
    "SMRTG", "SOKM", "TABGD", "TAVHL", "TCELL", "THYAO", "TKFEN", "TOASO",
    "TRALT", "TRGYO", "TSKB", "TTKOM", "TTRAK", "TUKAS", "TUPRS", "TURSG",
    "ULKER", "VAKBN", "VESTL", "YEOTK", "YKBNK", "ZOREN"
]

def calc_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / length, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / length, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def calc_dmi(df: pd.DataFrame, length: int = 14):
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    up, down = h.diff(), -l.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = tr.ewm(alpha=1 / length, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / length, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / length, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / length, adjust=False).mean()
    return plus_di, minus_di, adx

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

def detect_rsi_bull_div(
    low: pd.Series,
    rsi: pd.Series,
    lb_l: int = 5,
    lb_r: int = 3,
    range_min: int = 5,
    range_max: int = 60,
    rsi_max_first: float = 38.0,
    price_tol: float = 1.005,
    sig_window: int = 3,
):
    n = len(rsi)
    pivots = []
    for i in range(lb_l, n - lb_r):
        val = rsi.iat[i]
        if np.isnan(val):
            continue
        window = rsi.iloc[i - lb_l : i + lb_r + 1]
        if val <= window.min() and val < window.max():
            pivots.append(i)

    if len(pivots) < 2:
        return False, "YOK"

    last_bar = n - 1
    for idx in range(len(pivots) - 1, 0, -1):
        p_curr = pivots[idx]
        confirm_bar = p_curr + lb_r
        if last_bar - confirm_bar >= sig_window:
            break
        p_prev = pivots[idx - 1]
        dist = p_curr - p_prev
        if range_min <= dist <= range_max:
            rsi_prev, rsi_curr = float(rsi.iat[p_prev]), float(rsi.iat[p_curr])
            low_prev, low_curr = float(low.iat[p_prev]), float(low.iat[p_curr])
            if rsi_prev < rsi_max_first and rsi_curr > rsi_prev and low_curr <= low_prev * price_tol:
                return True, f"VAR ({rsi_prev:.0f}→{rsi_curr:.0f})"
    return False, "YOK"

def score_df(sym: str, df: pd.DataFrame, min_tl_vol_m: float = 50.0, atr_sl_mult: float = 1.4):
    try:
        df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
        if len(df) < 60:
            return None, None

        c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
        df["RSI"] = calc_rsi(c, 14)
        df["DI_PLUS"], df["DI_MINUS"], df["ADX"] = calc_dmi(df, 14)
        df["ST"], df["ST_DIR"] = calc_supertrend(df, 10, 3.0)
        df["EMA20"] = c.ewm(span=20, adjust=False).mean()
        df["EMA50"] = c.ewm(span=50, adjust=False).mean()

        # Likidite ve RVOL
        tl_vol20 = float((v * c).rolling(20).mean().iloc[-1])
        tl_vol_m = tl_vol20 / 1_000_000.0
        liq_ok = tl_vol_m >= min_tl_vol_m

        vol_sma20 = v.rolling(20).mean()
        vol_ratio_s = v / vol_sma20.replace(0, np.nan)
        rvol = float(vol_ratio_s.iloc[-1]) if pd.notna(vol_ratio_s.iloc[-1]) else 0.0
        peak_vol3 = float(vol_ratio_s.tail(4).max()) if len(vol_ratio_s) >= 4 else rvol

        # Mum kapanış kalitesi (v2: >= 0.55)
        last = float(c.iloc[-1])
        prev_close = float(c.iloc[-2])
        chg_pct = ((last - prev_close) / prev_close) * 100 if prev_close > 0 else 0.0
        candle_rng = float(h.iloc[-1] - l.iloc[-1])
        close_pos = float((last - l.iloc[-1]) / candle_rng) if candle_rng > 0 else 0.5
        strong_close = close_pos >= 0.55

        # Göstergeler
        st_bull = int(df["ST_DIR"].iloc[-1]) == -1
        adx_val = float(df["ADX"].iloc[-1])
        adx_prev = float(df["ADX"].iloc[-2])
        di_plus = float(df["DI_PLUS"].iloc[-1])
        di_minus = float(df["DI_MINUS"].iloc[-1])
        rsi_val = float(df["RSI"].iloc[-1])
        ema20 = float(df["EMA20"].iloc[-1])
        ema50 = float(df["EMA50"].iloc[-1])

        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        atr14 = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])

        # 1. DİP DÖNÜŞÜ (gerçek RSI 5/3 pozitif uyumsuzluk + hacim + ADX soğuma + güçlü kapanış)
        recent_div, div_txt = detect_rsi_bull_div(l, df["RSI"])
        adx_cool = adx_val >= 20.0 and adx_val <= adx_prev
        dip_raw = recent_div and peak_vol3 >= 1.5 and adx_cool and strong_close

        # 2. TREND DEVAM
        trend_raw = (
            st_bull and ema20 > ema50 and last > ema20
            and adx_val > 20.0 and adx_val > adx_prev
            and rvol >= 1.2 and 45.0 <= rsi_val <= 68.0 and strong_close
        )

        # 3. SIKIŞMA KIRILIM (100 bar %25 dilim)
        bb_mid = c.rolling(20).mean()
        bb_std = c.rolling(20).std()
        bb_up = bb_mid + 2.0 * bb_std
        bbw = (4.0 * bb_std) / bb_mid.replace(0, np.nan)
        bbw_thr = bbw.rolling(min(100, len(df))).quantile(0.25)
        is_sqz = pd.notna(bbw_thr.iloc[-2]) and bbw.iloc[-2] <= bbw_thr.iloc[-2]
        brk_raw = bool(is_sqz and last > float(bb_up.iloc[-1]) and rvol >= 1.8 and strong_close)

        # === v2 BİREBİR 0-100 PUANLAMA ===
        score = 0
        score += 50 if (dip_raw or trend_raw or brk_raw) else 0
        score += 20 if rvol >= 1.8 else (15 if rvol >= 1.4 else (10 if rvol >= 1.2 else 0))
        score += 15 if close_pos >= 0.70 else (10 if strong_close else 0)
        score += 10 if di_plus > di_minus else (5 if adx_val <= adx_prev else 0)
        score += 5 if liq_ok else 0
        score = min(score, 100)

        rejim = (
            "DİP DÖNÜŞÜ" if dip_raw
            else ("TREND DEVAM" if trend_raw else ("SIKIŞMA KIRILIM" if brk_raw else "BEKLE"))
        )

        sl = last - atr14 * atr_sl_mult
        tp1 = last + (last - sl) * 1.5
        tp2 = last + (last - sl) * 2.5

        info = {
            "Hisse": sym,
            "Skor": score,
            "Rejim": rejim,
            "Fiyat": round(last, 2),
            "Gün%": round(chg_pct, 2),
            "ST": "AL" if st_bull else "SAT",
            "RSI": round(rsi_val, 1),
            "ADX": round(adx_val, 1),
            "RVOL": round(rvol, 2),
            "Hacim(M TL)": round(tl_vol_m, 1),
            "Kapanış%": round(close_pos * 100, 0),
            "Uyumsuzluk": div_txt,
            "SL": round(sl, 2),
            "TP1": round(tp1, 2),
            "TP2": round(tp2, 2),
            "LiqOK": liq_ok,
        }
        return df, info
    except Exception:
        return None, None

@st.cache_data(ttl=900)
def fetch_single(symbol: str, min_tl_vol_m: float):
    sym = symbol.upper().strip().replace(".IS", "")
    df = yf.download(f"{sym}.IS", period="1y", interval="1d", progress=False, auto_adjust=False)
    if df.empty:
        return None, None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return score_df(sym, df, min_tl_vol_m=min_tl_vol_m)

@st.cache_data(ttl=900)
def scan_bist100(min_tl_vol_m: float):
    tickers = [f"{s}.IS" for s in BIST100_LIST]
    data = yf.download(
        tickers, period="1y", interval="1d",
        group_by="ticker", threads=True, progress=False, auto_adjust=False
    )
    rows = []
    for s in BIST100_LIST:
        tk = f"{s}.IS"
        try:
            if tk in data.columns.get_level_values(0):
                _, info = score_df(s, data[tk], min_tl_vol_m=min_tl_vol_m)
                if info:
                    rows.append(info)
        except Exception:
            continue
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["Skor", "RVOL"], ascending=[False, False]).reset_index(drop=True)

tab1, tab2 = st.tabs(["Tek Hisse Analiz", "BIST 100 v2 Tarama"])

with tab1:
    sym_in = st.text_input("BIST Hisse Kodu", value="HALKB").upper().strip()
    if st.button("Analiz Et", type="primary") or sym_in:
        with st.spinner(f"{sym_in} canlı verisi çekiliyor..."):
            df, info = fetch_single(sym_in, min_tl_vol_m=50.0)
        if not info:
            st.error("Veri alınamadı. Hisse kodunu kontrol et (örn: THYAO, ENERY, HALKB).")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("v2 Skor", f"{info['Skor']}/100", info["Rejim"])
            c2.metric("Fiyat", f"{info['Fiyat']} TL", f"Gün %{info['Gün%']} | RVOL {info['RVOL']}x")
            c3.metric("Stop (ATR)", f"{info['SL']} TL", f"ST: {info['ST']} | Uyum: {info['Uyumsuzluk']}")
            c4.metric("TP1 / TP2", f"{info['TP1']} / {info['TP2']} TL", f"Hacim: {info['Hacim(M TL)']}M TL")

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
    f1, f2, f3 = st.columns(3)
    min_tl_vol = f1.number_input("Min 20G Hacim (M TL)", min_value=0.0, max_value=500.0, value=50.0, step=10.0)
    min_skor = f2.slider("Minimum Skor", 0, 100, 45, 5)
    rejim_sec = f3.selectbox("Rejim Filtresi", ["Tümü", "DİP DÖNÜŞÜ", "TREND DEVAM", "SIKIŞMA KIRILIM", "BEKLE"])

    if st.button("BIST 100'ü v2 ile Tara", type="primary"):
        with st.spinner("BIST 100 hisseleri taranıyor..."):
            res = scan_bist100(min_tl_vol_m=min_tl_vol)
        if res.empty:
            st.error("Tarama verisi alınamadı, birkaç saniye sonra tekrar dene.")
        else:
            st.session_state["bist100_v2"] = res

    if "bist100_v2" in st.session_state:
        out = st.session_state["bist100_v2"].copy()
        out = out[(out["LiqOK"]) & (out["Skor"] >= min_skor)]
        if rejim_sec != "Tümü":
            out = out[out["Rejim"] == rejim_sec]
        st.caption(f"Taranan: {len(st.session_state['bist100_v2'])} hisse · Filtreye uyan: {len(out)} hisse")
        st.dataframe(out.drop(columns=["LiqOK"]), use_container_width=True, hide_index=True)

st.caption("Bilgilendirme amaçlıdır; yatırım tavsiyesi değildir.")
