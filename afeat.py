"""『いつでも』予想用の材料。判断時刻 T（分単位）で、確定した1時間足（終わりが T 以前）と T より前の1分足だけを使う。
features_any: 1時点ずつ（検証・PCツール用）／ build_grid: 学習用にまとめて計算
"""
import numpy as np, pandas as pd

PIP = 0.01
FEATS = ['ret_0.25h', 'ret_1h', 'ret_2h', 'ret_4h', 'ret_8h', 'ret_24h', 'ret_120h', 'pos24', 'pos120',
         'dist_hi24', 'dist_lo24', 'dist_pdh', 'dist_pdl', 'bb', 'rsi', 'vol_regime', 'sig_pips', 'hour_jst',
         'dow', 'dom', 'hour_ldn', 'hour_ny', 'gotobi', 'monthend', 'since7_pips']
H = pd.Timedelta(hours=1)


def gotobi_day(d):
    d = pd.Timestamp(d).normalize()
    if d.dayofweek >= 5:
        return False
    md = pd.date_range(d.replace(day=1), d + pd.offsets.MonthEnd(0)); wk = md[md.dayofweek < 5]
    for dd in (5, 10, 15, 20, 25, 99):
        c = wk[wk.day <= dd] if dd != 99 else wk
        if len(c) and c.max() == d:
            return True
    return False


def monthend_day(d):
    d = pd.Timestamp(d).normalize(); md = pd.date_range(d.replace(day=1), d + pd.offsets.MonthEnd(0)); wk = md[md.dayofweek < 5]
    return len(wk) > 0 and wk.max() == d


def frac_hour(T, tz):
    t = pd.Timestamp(T).tz_localize("Asia/Tokyo").tz_convert(tz)
    return t.hour + t.minute / 60


def features_any(T, px, h1, m1):
    T = pd.Timestamp(T); E = T.floor("h")
    hc = h1[h1.index <= E - H]
    r1 = hc.c.diff(); sig1 = r1.rolling(240, min_periods=200).std(); s = float(sig1.iloc[-1])
    mm = m1[m1.index < T]
    part = mm[mm.index >= E]
    pH = part.h.max() if len(part) else -np.inf; pL = part.l.min() if len(part) else np.inf

    def at_minute(when):
        if len(m1) and when >= m1.index[0]:
            i = m1.index.searchsorted(when)
            if i < len(m1):
                return float(m1.o.iat[i])
        i = h1.index.searchsorted(when)          # 1分足が無いほど昔：その時刻以降の最初の1時間足の始値
        return float(h1.o.iat[i]) if i < len(h1) else np.nan

    def at_hour(when):
        i = h1.index.searchsorted(when)
        return float(h1.o.iat[i]) if i < len(h1) else np.nan
    f = {}
    for hh in [0.25, 1, 2, 4, 8, 24]:
        f[f"ret_{hh}h"] = (px - at_minute(T - pd.Timedelta(minutes=int(hh * 60)))) / s
    f["ret_120h"] = (px - at_hour(T - pd.Timedelta(hours=120))) / s
    hi24 = max(hc.h.iloc[-24:].max(), pH); lo24 = min(hc.l.iloc[-24:].min(), pL)
    hi120 = max(hc.h.iloc[-120:].max(), pH); lo120 = min(hc.l.iloc[-120:].min(), pL)
    f["pos24"] = (px - lo24) / (hi24 - lo24 + 1e-9); f["pos120"] = (px - lo120) / (hi120 - lo120 + 1e-9)
    f["dist_hi24"] = (hi24 - px) / s; f["dist_lo24"] = (px - lo24) / s
    day = (hc.index - pd.Timedelta(hours=7)).normalize(); today = (T - pd.Timedelta(hours=7)).normalize()
    dh = hc.h.groupby(day).max(); dl = hc.l.groupby(day).min(); prev = dh.index[dh.index < today]
    f["dist_pdh"] = (dh[prev[-1]] - px) / s; f["dist_pdl"] = (px - dl[prev[-1]]) / s
    c20 = hc.c.iloc[-20:]; f["bb"] = (px - c20.mean()) / (c20.std() + 1e-9)
    d = hc.c.diff(); up = d.clip(lower=0).ewm(alpha=1/14).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1/14).mean()
    f["rsi"] = float((100 - 100 / (1 + up / (dn + 1e-12))).iloc[-1])
    f["vol_regime"] = float((sig1 / sig1.rolling(6000, min_periods=2000).median()).iloc[-1])
    f["sig_pips"] = s / PIP
    f["hour_jst"] = T.hour + T.minute / 60; f["dow"] = T.dayofweek; f["dom"] = T.day
    f["hour_ldn"] = frac_hour(T, "Europe/London"); f["hour_ny"] = frac_hour(T, "America/New_York")
    f["gotobi"] = int(gotobi_day(T)); f["monthend"] = int(monthend_day(T))
    f["since7_pips"] = (px - at_minute(T.normalize() + pd.Timedelta(hours=7))) / PIP if 8 <= T.hour <= 15 else 0.0
    f["_B1_pips"] = s / PIP
    return f


def build_grid(m1, step_min=10):
    """学習用: 平日の step_min 分おきの時刻で材料を計算（features_any と同じ定義）"""
    h1 = m1.resample("1h").agg({"o": "first", "h": "max", "l": "min", "c": "last"}).dropna()
    T_all = m1.index[(m1.index.minute % step_min == 0) & (m1.index.dayofweek < 5)]
    MT = m1.index.values; O = m1.o.values
    # 1時間足から作る系列（足の『終わり』の時刻で引く）
    r1 = h1.c.diff(); sig1 = r1.rolling(240, min_periods=200).std()
    volreg = sig1 / sig1.rolling(6000, min_periods=2000).median()
    d = h1.c.diff(); up = d.clip(lower=0).ewm(alpha=1/14).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1/14).mean()
    rsi = 100 - 100 / (1 + up / (dn + 1e-12))
    m20 = h1.c.rolling(20).mean(); s20 = h1.c.rolling(20).std()
    hi24 = h1.h.rolling(24, min_periods=1).max(); lo24 = h1.l.rolling(24, min_periods=1).min()
    hi120 = h1.h.rolling(120, min_periods=1).max(); lo120 = h1.l.rolling(120, min_periods=1).min()
    E = T_all.floor("h")
    j = h1.index.searchsorted((E - H).values, side="right") - 1          # 最後の確定足
    ok = j >= 0; T_all = T_all[ok]; E = E[ok]; j = j[ok]
    s = sig1.values[j]
    px = O[np.searchsorted(MT, T_all.values)]
    # 途中の時間の高値・安値（E 以降、T より前）
    hour_key = m1.index.floor("h")
    cumh = m1.h.groupby(hour_key).cummax().values; cuml = m1.l.groupby(hour_key).cummin().values
    k = np.searchsorted(MT, T_all.values) - 1
    has = (k >= 0) & (MT[np.clip(k, 0, None)] >= E.values)
    pH = np.where(has, cumh[np.clip(k, 0, None)], -np.inf); pL = np.where(has, cuml[np.clip(k, 0, None)], np.inf)
    F = pd.DataFrame(index=T_all)
    def om(when):
        i = np.clip(np.searchsorted(MT, when.values), 0, len(MT) - 1); return O[i]
    for hh in [0.25, 1, 2, 4, 8, 24]:
        F[f"ret_{hh}h"] = (px - om(T_all - pd.Timedelta(minutes=int(hh * 60)))) / s
    ih = np.clip(h1.index.searchsorted((T_all - pd.Timedelta(hours=120)).values), 0, len(h1) - 1)
    F["ret_120h"] = (px - h1.o.values[ih]) / s
    H24 = np.maximum(hi24.values[j], pH); L24 = np.minimum(lo24.values[j], pL)
    H120 = np.maximum(hi120.values[j], pH); L120 = np.minimum(lo120.values[j], pL)
    F["pos24"] = (px - L24) / (H24 - L24 + 1e-9); F["pos120"] = (px - L120) / (H120 - L120 + 1e-9)
    F["dist_hi24"] = (H24 - px) / s; F["dist_lo24"] = (px - L24) / s
    day = (h1.index - pd.Timedelta(hours=7)).normalize()
    dh = h1.h.groupby(day).max(); dl = h1.l.groupby(day).min()
    today = (T_all - pd.Timedelta(hours=7)).normalize()
    ip = dh.index.searchsorted(today.values) - 1
    F["dist_pdh"] = (dh.values[ip] - px) / s; F["dist_pdl"] = (px - dl.values[ip]) / s
    F["bb"] = (px - m20.values[j]) / (s20.values[j] + 1e-9)
    F["rsi"] = rsi.values[j]; F["vol_regime"] = volreg.values[j]; F["sig_pips"] = s / PIP
    F["hour_jst"] = T_all.hour + T_all.minute / 60; F["dow"] = T_all.dayofweek; F["dom"] = T_all.day
    tz = T_all.tz_localize("Asia/Tokyo")
    L = tz.tz_convert("Europe/London"); N = tz.tz_convert("America/New_York")
    F["hour_ldn"] = L.hour + L.minute / 60; F["hour_ny"] = N.hour + N.minute / 60
    days = pd.DatetimeIndex(sorted(set(T_all.normalize())))
    gset = {dd for dd in days if gotobi_day(dd)}; mset = {dd for dd in days if monthend_day(dd)}
    F["gotobi"] = T_all.normalize().isin(gset).astype(int); F["monthend"] = T_all.normalize().isin(mset).astype(int)
    p7 = om(T_all.normalize() + pd.Timedelta(hours=7))
    F["since7_pips"] = np.where((T_all.hour >= 8) & (T_all.hour <= 15), (px - p7) / PIP, 0.0)
    F["px"] = px; F["B1_pips"] = s / PIP
    return F
