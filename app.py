import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="BIST 100 Harmony2 & 3'lü Rejim", layout="wide")
st.title("BIST 100 — 3'lü Rejim v2 & Harmony2 Analiz")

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

# === ORTAK GÖSTERGELER ===
def flatten_cols(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df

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

def detect_rsi_bull_div(low: pd.Series, rsi: pd.Series, lb_l=5, lb_r=3, rmin=5, rmax=60, max_first=38.0, tol=1.005, win=3):
    n = len(rsi)
    pivots = []
    for i in range(lb_l, n - lb_r):
        val = rsi.iat[i]
        if np.isnan(val):
            continue
        w = rsi.iloc[i - lb_l : i + lb_r + 1]
        if val <= w.min() and val < w.max():
            pivots.append(i)
    if len(pivots) < 2:
        return False, "Uyumsuzluk yok"
    for idx in range(len(pivots) - 1, 0, -1):
        pc = pivots[idx]
        if (n - 1) - (pc + lb_r) >= win:
            break
        pp = pivots[idx - 1]
        if rmin <= (pc - pp) <= rmax:
            rp, rc = float(rsi.iat[pp]), float(rsi.iat[pc])
            lp, lc = float(low.iat[pp]), float(low.iat[pc])
            if rp < max_first and rc > rp and lc <= lp * tol:
                return True, f"Pozitif uyumsuzluk ({rp:.0f}→{rc:.0f})"
    return False, "Uyumsuzluk yok"

# === @reees HARMONICS XABCD TESPİT ===
HARMONIC_PATTERNS = {
    "Gartley":   {"ab_xa": (0.618, 0.618), "bc_ab": (0.382, 0.886), "ad_xa": (0.786, 0.786)},
    "Bat":       {"ab_xa": (0.382, 0.500), "bc_ab": (0.382, 0.886), "ad_xa": (0.886, 0.886)},
    "Butterfly": {"ab_xa": (0.786, 0.786), "bc_ab": (0.382, 0.886), "ad_xa": (1.272, 1.618)},
    "Crab":      {"ab_xa": (0.382, 0.618), "bc_ab": (0.382, 0.886), "ad_xa": (1.618, 1.618)},
    "Shark":     {"ab_xa": None,           "bc_ab": (1.130, 1.618), "ad_xa": (0.886, 1.130)},
    "Cypher":    {"ab_xa": (0.382, 0.618), "bc_ab": (1.130, 1.414), "ad_xa": (0.786, 0.786)},
}

def range_err_pct(val: float, lo: float, hi: float) -> float:
    if lo <= val <= hi:
        return 0.0
    return min(abs(val - lo) / lo, abs(val - hi) / hi) * 100.0

def find_swings(df: pd.DataFrame, left: int = 5, right: int = 3):
    pivots = []
    h, l = df["High"].values, df["Low"].values
    n = len(df)
    for i in range(left, n - right):
        if h[i] >= h[i - left : i + right + 1].max() and h[i] > h[i - left : i + right + 1].min():
            pivots.append(("H", i, float(h[i])))
        elif l[i] <= l[i - left : i + right + 1].min() and l[i] < l[i - left : i + right + 1].max():
            pivots.append(("L", i, float(l[i])))
    # Ardışık aynı yön pivotları birleştir
    cleaned = []
    for t, idx, price in pivots:
        if not cleaned or cleaned[-1][0] != t:
            cleaned.append((t, idx, price))
        else:
            if (t == "H" and price > cleaned[-1][2]) or (t == "L" and price < cleaned[-1][2]):
                cleaned[-1] = (t, idx, price)
    return cleaned

def detect_bullish_xabcd(df: pd.DataFrame, stop_pct: float = 6.0):
    swings = find_swings(df, left=5, right=3)
    if len(swings) < 4:
        return None
    last_close = float(df["Close"].iloc[-1])
    last_idx = len(df) - 1
    best = None

    # Son pivotları tara (en güncel D noktası son bar/son dip olsun)
    candidate_sets = []
    if len(swings) >= 5:
        for k in range(max(0, len(swings) - 8), len(swings) - 4):
            seq = swings[k : k + 5]
            if [s[0] for s in seq] == ["L", "H", "L", "H", "L"]:
                candidate_sets.append(seq)
    if len(swings) >= 4:
        seq4 = swings[-4:]
        if [s[0] for s in seq4] == ["L", "H", "L", "H"]:
            candidate_sets.append(seq4 + [("L", last_idx, float(df["Low"].iloc[-1]))])

    for seq in candidate_sets:
        (tX, iX, X), (_, iA, A), (_, iB, B), (_, iC, C), (_, iD, D) = seq
        xa = A - X
        ab = A - B
        bc = C - B
        ad = A - D
        if xa <= 0 or ab <= 0 or bc <= 0 or ad <= 0:
            continue
        ab_xa = ab / xa
        bc_ab = bc / ab
        ad_xa = ad / xa

        for name, rule in HARMONIC_PATTERNS.items():
            errs = []
            if rule["ab_xa"] is not None:
                errs.append(range_err_pct(ab_xa, *rule["ab_xa"]))
            errs.append(range_err_pct(bc_ab, *rule["bc_ab"]))
            errs.append(range_err_pct(ad_xa, *rule["ad_xa"]))
            max_err = max(errs)
            avg_err = float(np.mean(errs))
            if max_err <= 15.0:
                kalite = "Yüksek Kalite" if max_err <= 10.0 else "Orta Kalite (Esnek)"
                harm_puan = 30 if max_err <= 10.0 else 20
                ideal_ad = float(np.mean(rule["ad_xa"]))
                prz = A - xa * ideal_ad
                stop = D * (1 - stop_pct / 100.0)
                leg = (C - D) if name == "Cypher" else ad
                t1 = D + 0.382 * leg
                t2 = D + 0.618 * leg
                dist_prz_pct = abs(last_close - prz) / prz * 100 if prz > 0 else 999.0
                if last_close < stop:
                    h_score = 4
                elif dist_prz_pct <= 2.0 and avg_err <= 10.0:
                    h_score = 28
                elif dist_prz_pct <= 6.0 or avg_err <= 12.0:
                    h_score = 21
                else:
                    h_score = 13

                risk = last_close - stop
                rr1 = (t1 - last_close) / risk if risk > 0 else 0.0
                rr2 = (t2 - last_close) / risk if risk > 0 else 0.0

                cand = {
                    "name": f"Bullish {name}",
                    "score": h_score,
                    "err": round(avg_err, 1),
                    "pts": [("X", iX, X), ("A", iA, A), ("B", iB, B), ("C", iC, C), ("D", iD, D)],
                    "prz": round(prz, 2),
                    "stop": round(stop, 2),
                    "t1": round(t1, 2),
                    "t2": round(t2, 2),
                    "rr1": round(rr1, 2),
                    "rr2": round(rr2, 2),
                    "ratios": f"AB/XA={'NA' if name=='Shark' else f'{ab_xa:.3f}'} · BC/AB={bc_ab:.3f} · AD/XA={ad_xa:.3f}",
                    "dist_prz": round(dist_prz_pct, 1),
                }
                if best is None or (cand["score"], -cand["err"]) > (best["score"], -best["err"]):
                    best = cand
    return best

# === 3'LÜ REJİM v2 TARAMA MOTORU ===
def score_v2(sym: str, df: pd.DataFrame, min_tl_vol_m: float = 50.0, atr_sl_mult: float = 1.4):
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

        tl_vol_m = float((v * c).rolling(20).mean().iloc[-1]) / 1_000_000.0
        liq_ok = tl_vol_m >= min_tl_vol_m
        vol_sma20 = v.rolling(20).mean()
        vol_ratio_s = v / vol_sma20.replace(0, np.nan)
        rvol = float(vol_ratio_s.iloc[-1]) if pd.notna(vol_ratio_s.iloc[-1]) else 0.0
        peak_vol3 = float(vol_ratio_s.tail(4).max()) if len(vol_ratio_s) >= 4 else rvol

        last = float(c.iloc[-1])
        prev_c = float(c.iloc[-2])
        chg_pct = ((last - prev_c) / prev_c) * 100 if prev_c > 0 else 0.0
        rng = float(h.iloc[-1] - l.iloc[-1])
        close_pos = float((last - l.iloc[-1]) / rng) if rng > 0 else 0.5
        strong_close = close_pos >= 0.55

        st_bull = int(df["ST_DIR"].iloc[-1]) == -1
        adx_val = float(df["ADX"].iloc[-1])
        adx_prev = float(df["ADX"].iloc[-2])
        di_plus = float(df["DI_PLUS"].iloc[-1])
        di_minus = float(df["DI_MINUS"].iloc[-1])
        rsi_val = float(df["RSI"].iloc[-1])
        ema20, ema50 = float(df["EMA20"].iloc[-1]), float(df["EMA50"].iloc[-1])

        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        atr14 = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])

        recent_div, div_txt = detect_rsi_bull_div(l, df["RSI"])
        dip_raw = recent_div and peak_vol3 >= 1.5 and (adx_val >= 20 and adx_val <= adx_prev) and strong_close
        trend_raw = st_bull and ema20 > ema50 and last > ema20 and adx_val > 20 and adx_val > adx_prev and rvol >= 1.2 and 45 <= rsi_val <= 68 and strong_close

        bb_mid = c.rolling(20).mean()
        bb_std = c.rolling(20).std()
        bb_up = bb_mid + 2 * bb_std
        bbw = (4 * bb_std) / bb_mid.replace(0, np.nan)
        bbw_thr = bbw.rolling(min(100, len(df))).quantile(0.25)
        brk_raw = bool(pd.notna(bbw_thr.iloc[-2]) and bbw.iloc[-2] <= bbw_thr.iloc[-2] and last > float(bb_up.iloc[-1]) and rvol >= 1.8 and strong_close)

        score = 0
        score += 50 if (dip_raw or trend_raw or brk_raw) else 0
        score += 20 if rvol >= 1.8 else (15 if rvol >= 1.4 else (10 if rvol >= 1.2 else 0))
        score += 15 if close_pos >= 0.70 else (10 if strong_close else 0)
        score += 10 if di_plus > di_minus else (5 if adx_val <= adx_prev else 0)
        score += 5 if liq_ok else 0
        score = min(score, 100)

        rejim = "DİP DÖNÜŞÜ" if dip_raw else ("TREND DEVAM" if trend_raw else ("SIKIŞMA KIRILIM" if brk_raw else "BEKLE"))
        sl = last - atr14 * atr_sl_mult
        tp1 = last + (last - sl) * 1.5
        info = {
            "Hisse": sym, "Skor": score, "Rejim": rejim, "Fiyat": round(last, 2),
            "Gün%": round(chg_pct, 2), "ST": "AL" if st_bull else "SAT",
            "RSI": round(rsi_val, 1), "ADX": round(adx_val, 1), "RVOL": round(rvol, 2),
            "Hacim(M TL)": round(tl_vol_m, 1), "Uyumsuzluk": "VAR" if recent_div else "YOK",
            "SL": round(sl, 2), "TP1": round(tp1, 2), "LiqOK": liq_ok,
        }
        return df, info
    except Exception:
        return None, None

# === TAM 4 KATMANLI HARMONY2 MOTORU ===
@st.cache_data(ttl=600)
def run_harmony2(symbol: str, stop_pct: float = 6.0):
    sym = symbol.upper().strip().replace(".IS", "")
    df = flatten_cols(yf.download(f"{sym}.IS", period="1y", interval="1d", progress=False, auto_adjust=False))
    if df.empty or len(df) < 60:
        return None
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()

    # 4S SuperTrend için 1 saatlik veri çek
    st4_bull = None
    try:
        df1h = flatten_cols(yf.download(f"{sym}.IS", period="60d", interval="1h", progress=False, auto_adjust=False))
        if not df1h.empty:
            df4h = df1h.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
            if len(df4h) >= 20:
                _, st4_dir = calc_supertrend(df4h, 10, 3.0)
                st4_bull = int(st4_dir.iloc[-1]) == -1
    except Exception:
        st4_bull = None

    # XU100 canlı kıyas
    xu_note = "XU100 verisi alınamadı"
    try:
        xu = flatten_cols(yf.download("XU100.IS", period="1y", interval="1d", progress=False, auto_adjust=False)).dropna()
        if len(xu) >= 22:
            xu_g = (float(xu["Close"].iloc[-1]) / float(xu["Close"].iloc[-2]) - 1) * 100
            xu_1a = (float(xu["Close"].iloc[-1]) / float(xu["Close"].iloc[-22]) - 1) * 100
            h_g = (float(df["Close"].iloc[-1]) / float(df["Close"].iloc[-2]) - 1) * 100
            h_1a = (float(df["Close"].iloc[-1]) / float(df["Close"].iloc[-22]) - 1) * 100
            rel = "göreli güçlü" if h_1a > xu_1a else "göreli zayıf"
            xu_note = f"XU100 gün {xu_g:+.2f}% / 1A {xu_1a:+.2f}% | {sym} gün {h_g:+.2f}% / 1A {h_1a:+.2f}% ({rel})"
    except Exception:
        pass

    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    last = float(c.iloc[-1])
    df["ST"], df["ST_DIR"] = calc_supertrend(df, 10, 3.0)
    df["RSI"] = calc_rsi(c, 14)
    df["Tenkan"] = (h.rolling(9).max() + l.rolling(9).min()) / 2
    df["Kijun"] = (h.rolling(26).max() + l.rolling(26).min()) / 2
    df["SpanA"] = ((df["Tenkan"] + df["Kijun"]) / 2).shift(26)
    df["SpanB"] = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    fut_a = float((df["Tenkan"].iloc[-1] + df["Kijun"].iloc[-1]) / 2)
    fut_b = float((h.rolling(52).max().iloc[-1] + l.rolling(52).min().iloc[-1]) / 2)

    # 1. XABCD (30p)
    harm = detect_bullish_xabcd(df, stop_pct=stop_pct)
    s_harm = harm["score"] if harm else 4

    # 2. SuperTrend (25p)
    st1_bull = int(df["ST_DIR"].iloc[-1]) == -1
    if st4_bull is None:
        s_st = 25 if st1_bull else 0
        st_lbl = f"1G {'AL' if st1_bull else 'SAT'} (4S yok)"
    else:
        if st1_bull and st4_bull:
            s_st = 25
        elif st1_bull and not st4_bull:
            s_st = 15
        elif not st1_bull and st4_bull:
            s_st = 10
        else:
            s_st = 0
        st_lbl = f"1G {'AL' if st1_bull else 'SAT'} / 4S {'AL' if st4_bull else 'SAT'}"

    # 3. Ichimoku (25p)
    span_a_now = float(df["SpanA"].iloc[-1]) if pd.notna(df["SpanA"].iloc[-1]) else fut_a
    span_b_now = float(df["SpanB"].iloc[-1]) if pd.notna(df["SpanB"].iloc[-1]) else fut_b
    k_top, k_bot = max(span_a_now, span_b_now), min(span_a_now, span_b_now)
    tenkan_now, kijun_now = float(df["Tenkan"].iloc[-1]), float(df["Kijun"].iloc[-1])
    chikou_ok = last > float(c.iloc[-27])
    s_ichi = (10 if last > k_top else (5 if last >= k_bot else 0))
    s_ichi += (5 if tenkan_now > kijun_now else (2 if abs(tenkan_now - kijun_now) < 1e-6 else 0))
    s_ichi += (5 if fut_a > fut_b else 0)
    s_ichi += (5 if chikou_ok else 0)

    # 4. Ana Fibonacci Confluence (20p)
    hi52, lo52 = float(h.max()), float(l.min())
    rng52 = hi52 - lo52
    fibs = {r: hi52 - rng52 * r for r in [0.236, 0.382, 0.500, 0.618, 0.786]}
    fibs[1.272] = hi52 + rng52 * 0.272
    key_hit = None
    s_fib = 6
    for r in [0.618, 0.786]:
        if abs(last - fibs[r]) / fibs[r] <= 0.025 and last >= fibs[r] * 0.99:
            s_fib = 18
            key_hit = f"{r} ({fibs[r]:.2f} TL)"
            break
    if key_hit is None:
        for r in [0.382, 0.500]:
            if abs(last - fibs[r]) / fibs[r] <= 0.025:
                s_fib = 13
                key_hit = f"{r} ({fibs[r]:.2f} TL)"
                break
    if key_hit is None:
        if last >= hi52 * 0.985:
            s_fib = 4
            key_hit = f"52H zirve direnci ({hi52:.2f} TL)"
        else:
            key_hit = "Belirgin confluence yok"

    # Toplam & Risk Freni
    total = s_harm + s_st + s_ichi + s_fib
    risk_brake = False
    if harm and last < harm["stop"] and (not st1_bull) and last < k_bot:
        total = min(total, 39)
        risk_brake = True

    if total >= 75:
        verdict = "GÜÇLÜ AL"
    elif total >= 55:
        verdict = "KADEMELİ AL / TEYİT BEKLE"
    elif total >= 40:
        verdict = "NÖTR / İZLE"
    else:
        verdict = "SAT / UZAK DUR"

    vol20 = float(v.rolling(20).mean().iloc[-1])
    rvol = float(v.iloc[-1] / vol20) if vol20 > 0 else 0.0
    _, rsi_div = detect_rsi_bull_div(l, df["RSI"])

    return {
        "sym": sym, "df": df, "last": last, "total": total, "verdict": verdict,
        "risk_brake": risk_brake, "s_harm": s_harm, "harm": harm,
        "s_st": s_st, "st_lbl": st_lbl, "s_ichi": s_ichi,
        "k_top": k_top, "k_bot": k_bot, "tenkan": tenkan_now, "kijun": kijun_now,
        "fut_green": fut_a > fut_b, "chikou_ok": chikou_ok,
        "s_fib": s_fib, "fibs": fibs, "key_hit": key_hit, "hi52": hi52, "lo52": lo52,
        "vol": int(v.iloc[-1]), "rvol": round(rvol, 2),
        "rsi": round(float(df["RSI"].iloc[-1]), 1), "rsi_div": rsi_div, "xu_note": xu_note,
    }

@st.cache_data(ttl=900)
def scan_bist100(min_tl_vol_m: float):
    tickers = [f"{s}.IS" for s in BIST100_LIST]
    data = yf.download(tickers, period="1y", interval="1d", group_by="ticker", threads=True, progress=False, auto_adjust=False)
    rows = []
    for s in BIST100_LIST:
        tk = f"{s}.IS"
        try:
            if tk in data.columns.get_level_values(0):
                _, info = score_v2(s, data[tk], min_tl_vol_m=min_tl_vol_m)
                if info:
                    rows.append(info)
        except Exception:
            continue
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["Skor", "RVOL"], ascending=[False, False]).reset_index(drop=True)

# === ARAYÜZ ===
if "h2_sym" not in st.session_state:
    st.session_state["h2_sym"] = "HALKB"

tab_scan, tab_h2 = st.tabs(["1. BIST 100 v2 Tarama", "2. Harmony2 Derin Analiz"])

with tab_scan:
    f1, f2, f3 = st.columns(3)
    min_tl_vol = f1.number_input("Min 20G Hacim (M TL)", 0.0, 500.0, 50.0, 10.0)
    min_skor = f2.slider("Minimum Skor", 0, 100, 45, 5)
    rejim_sec = f3.selectbox("Rejim Filtresi", ["Tümü", "DİP DÖNÜŞÜ", "TREND DEVAM", "SIKIŞMA KIRILIM", "BEKLE"])

    if st.button("BIST 100'ü v2 ile Tara", type="primary"):
        with st.spinner("BIST 100 taranıyor..."):
            res = scan_bist100(min_tl_vol_m=min_tl_vol)
        if res.empty:
            st.error("Tarama verisi alınamadı, tekrar dene.")
        else:
            st.session_state["bist100_v2"] = res

    if "bist100_v2" in st.session_state:
        out = st.session_state["bist100_v2"].copy()
        out = out[(out["LiqOK"]) & (out["Skor"] >= min_skor)]
        if rejim_sec != "Tümü":
            out = out[out["Rejim"] == rejim_sec]
        st.caption(f"Taranan: {len(st.session_state['bist100_v2'])} hisse · Filtreye uyan: {len(out)} hisse")
        st.dataframe(out.drop(columns=["LiqOK"]), use_container_width=True, hide_index=True)

        if not out.empty:
            pick = st.selectbox("Harmony2'ye gönderilecek hisse", out["Hisse"].tolist())
            if st.button("Bu Hisseyi Harmony2 Sekmesinde Hazırla"):
                st.session_state["h2_sym"] = pick
                st.success(f"{pick} seçildi! Üstten '2. Harmony2 Derin Analiz' sekmesine geç.")

with tab_h2:
    c_in1, c_in2 = st.columns([2, 1])
    sym_in = c_in1.text_input("Hisse Kodu", value=st.session_state["h2_sym"]).upper().strip()
    stop_pct = c_in2.number_input("Harmonik Stop % (D altı)", 3.0, 12.0, 6.0, 0.5)

    if st.button("Harmony2 Analizini Çalıştır", type="primary") or sym_in:
        with st.spinner(f"{sym_in} için 4 katmanlı Harmony2 hesaplanıyor..."):
            r = run_harmony2(sym_in, stop_pct=stop_pct)
        if not r:
            st.error("Veri alınamadı. Hisse kodunu kontrol et.")
        else:
            if r["risk_brake"]:
                st.error("RİSK FRENİ AKTİF: Harmonik stop kırıldı ve trend negatif (maks. puan 39).")

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Harmony2 Skoru", f"{r['total']} / 100", r["verdict"])
            k2.metric("Güncel Fiyat", f"{r['last']:.2f} TL", f"RVOL {r['rvol']}x")
            if r["harm"]:
                k3.metric("Stop (Harmonik)", f"{r['harm']['stop']} TL", r["harm"]["name"])
                k4.metric("T1 / T2 Hedef", f"{r['harm']['t1']} / {r['harm']['t2']} TL", f"R/R {r['harm']['rr1']} / {r['harm']['rr2']}")
            else:
                k3.metric("52H Destek / Zirve", f"{r['lo52']:.2f} / {r['hi52']:.2f}", "Aktif XABCD yok")
                k4.metric("1.272 Uzatma", f"{r['fibs'][1.272]:.2f} TL", r["st_lbl"])

            # 4 Katman Puan Tablosu
            tbl = pd.DataFrame([
                {"Katman": "@reees Harmonics (XABCD)", "Puan": f"{r['s_harm']} / 30", "Detay": f"{r['harm']['name']} ({r['harm']['ratios']}, hata %{r['harm']['err']})" if r["harm"] else "Uygun alım yönlü XABCD yok"},
                {"Katman": "SuperTrend (10, 3.0)", "Puan": f"{r['s_st']} / 25", "Detay": r["st_lbl"]},
                {"Katman": "Ichimoku (9, 26, 52)", "Puan": f"{r['s_ichi']} / 25", "Detay": f"Kumo {r['k_bot']:.2f}–{r['k_top']:.2f} | Tenkan {r['tenkan']:.2f} / Kijun {r['kijun']:.2f} | {'Yeşil' if r['fut_green'] else 'Kırmızı'} bulut"},
                {"Katman": "Ana Fib Confluence", "Puan": f"{r['s_fib']} / 20", "Detay": r["key_hit"]},
            ])
            st.dataframe(tbl, use_container_width=True, hide_index=True)

            # Ek Teyit (Puana dahil değil)
            st.info(
                f"**Ek Teyit (puana dahil değil)**  \n"
                f"• **Hacim:** {r['vol']:,} lot (`20G` ort. oran: **{r['rvol']}x**)  \n"
                f"• **RSI(14):** {r['rsi']} — {r['rsi_div']}  \n"
                f"• **Endeks:** {r['xu_note']}"
            )

            # Etkileşimli Plotly Mum Grafiği
            df = r["df"]
            view_start = max(0, len(df) - 120)
            if r["harm"]:
                view_start = min(view_start, max(0, r["harm"]["pts"][0][1] - 5))
            view = df.iloc[view_start:]

            fig = go.Figure()
            # Ichimoku Bulutu
            fig.add_trace(go.Scatter(x=view.index, y=view["SpanA"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(
                x=view.index, y=view["SpanB"], fill="tonexty",
                fillcolor="rgba(120, 144, 156, 0.18)", line=dict(width=0), name="Ichimoku Kumo"
            ))
            # Mumlar
            fig.add_trace(go.Candlestick(
                x=view.index, open=view["Open"], high=view["High"], low=view["Low"], close=view["Close"], name=r["sym"]
            ))
            # SuperTrend
            fig.add_trace(go.Scatter(x=view.index, y=view["ST"], mode="lines", name="SuperTrend", line=dict(color="orange", width=1.8)))
            # Ana Fib 0.618 / 0.786
            fig.add_hline(y=r["fibs"][0.618], line_dash="dot", line_color="goldenrod", annotation_text=f"Fib 0.618 ({r['fibs'][0.618]:.2f})")
            fig.add_hline(y=r["fibs"][0.786], line_dash="dot", line_color="sienna", annotation_text=f"Fib 0.786 ({r['fibs'][0.786]:.2f})")

            # XABCD mor kesikli çizgi
            if r["harm"]:
                pts = r["harm"]["pts"]
                px = [df.index[p[1]] for p in pts]
                py = [p[2] for p in pts]
                pl = [f"{p[0]} {p[2]:.2f}" for p in pts]
                fig.add_trace(go.Scatter(
                    x=px, y=py, mode="lines+markers+text", text=pl, textposition="top center",
                    name=r["harm"]["name"], line=dict(color="purple", width=2.2, dash="dash")
                ))
                fig.add_hline(y=r["harm"]["stop"], line_dash="dash", line_color="red", annotation_text=f"SL {r['harm']['stop']}")
                fig.add_hline(y=r["harm"]["t1"], line_dash="dash", line_color="green", annotation_text=f"T1 {r['harm']['t1']}")
                fig.add_hline(y=r["harm"]["t2"], line_dash="dash", line_color="darkgreen", annotation_text=f"T2 {r['harm']['t2']}")

            fig.update_layout(height=540, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=24, b=10))
            st.plotly_chart(fig, use_container_width=True)

st.caption("Bilgilendirme amaçlıdır; yatırım tavsiyesi değildir.")
