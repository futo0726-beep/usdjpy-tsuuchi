# -*- coding: utf-8 -*-
"""ドル円 抜け追随の通知ツール（予想ページと同じモデル：全期間学習＋指標日程＋祝日＋直近の動きの忙しさ、2026-11-24版）
MT5（起動・ログイン済み）から値動きを読み、10分ごとに計算する。売買は一切しない。
  yosou3.bat          … 今の予想を1回表示
  yosou3_tsuuchi.bat  … 10分ごとに計算して、抜け追随の条件を満たしたらスマホに通知（EA経由）
"""
import os, sys, json, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from afeat import features_any

COST_NOTE = "過去の検証では1回平均+0.5pips（まだ偶然と区別できない）"
INFO = json.load(open(os.path.join(HERE, "info.json"), encoding="utf-8"))
EV = pd.DataFrame(INFO["events"], columns=["ms", "kind"])
EV["t"] = pd.to_datetime(EV.ms, unit="ms")
JP_HOL = set(INFO["jp_hol"]); US_HOL = set(INFO["us_hol"])
NAMES = {"nfp": "米雇用統計", "cpi": "米CPI", "fomc": "FOMC", "boj": "日銀会合"}


def server_to_jst(sec):
    """OANDAのMT5サーバー時間(ニューヨーク時間+7時間)を日本時間に直す"""
    t = pd.to_datetime(np.asarray(sec), unit="s") - pd.Timedelta(hours=7)
    t = pd.DatetimeIndex(t).tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward")
    return t.tz_convert("Asia/Tokyo").tz_localize(None)


def load_mt5():
    import MetaTrader5 as mt5
    if not mt5.initialize():
        raise RuntimeError(f"MT5につながりません。MT5を起動してログインしてください。{mt5.last_error()}")
    try:
        syms = [s.name for s in (mt5.symbols_get() or []) if s.name.upper().startswith("USDJPY")]
        if not syms:
            raise RuntimeError("USDJPYが見つかりません")
        sym = sorted(syms, key=len)[0]; mt5.symbol_select(sym, True)
        common = os.path.join(mt5.terminal_info().commondata_path, "Files")

        def get(tf, n):
            r = None
            for k in (n, n // 2, n // 4):
                r = mt5.copy_rates_from_pos(sym, tf, 0, k)
                if r is not None and len(r) > 0:
                    break
            if r is None or len(r) == 0:
                raise RuntimeError("値動きのデータが取れません")
            df = pd.DataFrame(r); df.index = server_to_jst(df["time"].values)
            df = df[df.index.notna()][["open", "high", "low", "close"]]; df.columns = list("ohlc")
            return df[~df.index.duplicated()].sort_index()
        h1 = get(mt5.TIMEFRAME_H1, 9000)
        m1 = get(mt5.TIMEFRAME_M1, 5000)
    finally:
        mt5.shutdown()
    return sym, h1, m1, common


def extra_features(T):
    CAP = 360.0; f = {}
    for kind in [None, "nfp", "cpi", "fomc", "boj"]:
        ev = EV if kind is None else EV[EV.kind == kind]
        nxt = ((ev.t[ev.t >= T] - T).dt.total_seconds() / 60).min()
        lst = ((T - ev.t[ev.t <= T]).dt.total_seconds() / 60).min()
        nm = kind or "event"
        f[f"min_to_{nm}"] = min(CAP, nxt) if pd.notna(nxt) else CAP
        f[f"min_since_{nm}"] = min(CAP, lst) if pd.notna(lst) else CAP
    ny = pd.Timestamp(T).tz_localize("Asia/Tokyo").tz_convert("America/New_York")
    md = T.month * 100 + T.day
    f["jp_hol"] = int(T.strftime("%Y%m%d") in JP_HOL); f["us_hol"] = int(ny.strftime("%Y%m%d") in US_HOL)
    f["yearend"] = int(md >= 1224 or md <= 103)
    return f


def move_features(T, m1, s):
    """直近15分・1時間・4時間の動きの忙しさ・まっすぐ度・値幅（予想ページの moveFeatures と同じ。1分足の本数で数える）"""
    mm = m1[m1.index < T]; C = mm.c.values; Hh = mm.h.values; L = mm.l.values; k = len(mm); f = {}
    for nm, n in (("15m", 15), ("1h", 60), ("4h", 240)):
        a = max(k - n, 0)
        path = float(np.abs(np.diff(C[a:k])).sum()) if k - a > 1 else 0.0
        net = float(C[k - 1] - C[a]) if k else 0.0
        f[f"pur_{nm}"] = net / path if path > 0 else 0.0
        f[f"path_{nm}"] = path / s
    for nm, n in (("1h", 60), ("4h", 240)):
        a = max(k - n, 0)
        f[f"rng_{nm}"] = float(Hh[a:k].max() - L[a:k].min()) / s if k > a else np.nan
    return f


def calibrate(p, cal):
    v = [float(np.interp(p[k], *cal[str(k)])) for k in range(3)]
    s = sum(v); return [x / s for x in v]


_MODELS = {}


def load_model(H):
    """日本語を含むフォルダ（デスクトップなど）でも読めるように、中身を文字として渡す"""
    import lightgbm as lgb
    if H not in _MODELS:
        with open(os.path.join(HERE, f"model_v2_H{H}.txt"), encoding="utf-8") as fh:
            _MODELS[H] = lgb.Booster(model_str=fh.read())
    return _MODELS[H]


def predict(now=None):
    import lightgbm as lgb
    sym, h1, m1, common = load_mt5()
    now = now or pd.Timestamp.now(tz="Asia/Tokyo").tz_localize(None)
    T = now.floor("min")
    stale = (now - m1.index.max()) > pd.Timedelta(minutes=15)
    px = float(m1.o.loc[T]) if T in m1.index else float(m1.c.iat[-1])
    f = features_any(T, px, h1[h1.index < T], m1[m1.index <= T])
    f.update(extra_features(T))
    f.update(move_features(T, m1, f["_B1_pips"] * 0.01))
    X = np.array([[f[k] for k in INFO["feats"]]])
    st = T.hour + T.minute / 60
    res = {"T": T, "px": px, "sym": sym, "stale": stale, "common": common, "H": {}, "bo": None}
    for H in (1, 2):
        if st < 8 and st + H > 5:
            res["H"][H] = None; continue
        raw = load_model(H).predict(X)[0]
        res["H"][H] = {"p": calibrate(raw, INFO["calib"][str(H)]), "w": f["_B1_pips"] * np.sqrt(H), "raw": [float(v) for v in raw]}
        if H == 2 and 1 - raw[0] >= INFO["bo_thr"]:
            res["bo"] = {"e": res["H"][2]["w"] / 2, "B": res["H"][2]["w"], "until": T + pd.Timedelta(hours=2), "raw": 1 - raw[0]}
    nxt = EV[EV.t >= T - pd.Timedelta(hours=1)].head(1)
    res["ev"] = (NAMES[nxt.kind.iat[0]], nxt.t.iat[0]) if len(nxt) else None
    return res


def message(r):
    b = r["bo"]; h1 = r["H"].get(1); h2 = r["H"].get(2)
    s = (f"【抜け追随】{r['T']:%m/%d %H:%M} {r['px']:.3f}円 {b['until']:%H:%M}まで: "
         f"+{b['e']:.1f}pipsで買い/−{b['e']:.1f}pipsで売り 利確そこから{b['B']:.1f}pips 損切り今の値段 "
         f"(2h もみ{h2['p'][0]*100:.0f}%)")
    return s[:250]


def show(r):
    print("=" * 56); print(f" ドル円 予想  {r['sym']}  {r['T']:%Y-%m-%d %H:%M}（日本時間）  {r['px']:.3f}円"); print("=" * 56)
    for H in (1, 2):
        h = r["H"].get(H)
        if not h:
            print(f" {H}時間先 : （この時間は予想しません）"); continue
        m, u, d = h["p"]
        print(f" {H}時間先（〜{r['T']+pd.Timedelta(hours=H):%H:%M}・幅±{h['w']:.0f}pips）: もみ {m*100:3.0f}%  上 {u*100:3.0f}%  下 {d*100:3.0f}%")
    if r["ev"]:
        print(f" 次の大きな発表: {r['ev'][0]} {r['ev'][1]:%m/%d %H:%M}")
    if r["bo"]:
        b = r["bo"]
        print("-" * 56); print(f" ★抜け追随の条件を満たしています（記録のみ・検証中）{b['until']:%H:%M}まで")
        print(f"   今の値段から +{b['e']:.1f}pips で買い → 利確 さらに+{b['B']:.1f}pips／損切り 今の値段")
        print(f"   今の値段から −{b['e']:.1f}pips で売り → 利確 さらに−{b['B']:.1f}pips／損切り 今の値段")
        print(f"   {COST_NOTE}")
    else:
        print(" 抜け追随の条件: なし")
    if r["stale"]:
        print(" ※ データが古いです（市場が閉まっている時間かもしれません）")


def write_notice(r):
    msg = message(r)
    os.makedirs(r["common"], exist_ok=True)
    tmp = os.path.join(r["common"], "yosou_msg.tmp"); dst = os.path.join(r["common"], "yosou_msg.txt")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{int(r['T'].timestamp())}\n{msg}\n")
    os.replace(tmp, dst)
    return msg


def main():
    if "--loop" not in sys.argv:
        show(predict()); return
    print("10分ごとに計算して、抜け追随の条件を満たしたらスマホに通知します。止めるときはこの画面を閉じてください。")
    busy_until = None
    while True:
        try:
            now = pd.Timestamp.now(tz="Asia/Tokyo").tz_localize(None)
            r = predict(now)
            line = f"{r['T']:%m/%d %H:%M} {r['px']:.3f}円"
            h2 = r["H"].get(2)
            if h2: line += f"  2時間: もみ{h2['p'][0]*100:.0f}% 上{h2['p'][1]*100:.0f}% 下{h2['p'][2]*100:.0f}%"
            if r["stale"]:
                line += "  （市場が閉まっている）"
            elif r["bo"] and (busy_until is None or r["T"] >= busy_until):
                busy_until = r["bo"]["until"]          # 2時間は次の通知を出さない（検証と同じ）
                line += "  → 通知: " + write_notice(r)
            print(line, flush=True)
        except Exception as e:
            print("エラー（次回また試します）:", e, flush=True)
        now = pd.Timestamp.now(); nxt = now.floor("10min") + pd.Timedelta(minutes=10, seconds=30)
        time.sleep(max(30, (nxt - now).total_seconds()))


if __name__ == "__main__":
    main()
