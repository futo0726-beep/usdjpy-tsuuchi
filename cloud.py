# -*- coding: utf-8 -*-
"""ドル円 抜け追随の通知（クラウド版）。GitHub Actions で10分ごとに動き、条件を満たしたら ntfy でスマホに通知する。
値段は Yahoo Finance（JPY=X）。モデルと計算は予想ページ・PC版と同じ。売買は一切しない。"""
import os, sys, json, urllib.request
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import yosou3 as Y
import record as REC

STATE = os.path.join(HERE, "state.json")
SIG = os.path.join(HERE, "signals.csv")
TOPIC = os.environ.get("NTFY_TOPIC", "")
LAST = {"m1": pd.DataFrame(columns=list("ohlc"))}


def load_yahoo():
    import yfinance as yf
    def get(interval, period):
        d = yf.download("JPY=X", interval=interval, period=period, progress=False, auto_adjust=False)
        if d is None or len(d) == 0:
            raise RuntimeError(f"値段が取れません ({interval})")
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d[["Open", "High", "Low", "Close"]].dropna(); d.columns = list("ohlc")
        idx = pd.DatetimeIndex(d.index)
        idx = (idx.tz_localize("UTC") if idx.tz is None else idx).tz_convert("Asia/Tokyo").tz_localize(None)
        d.index = idx
        return d[~d.index.duplicated()].sort_index()
    h1 = get("1h", "730d"); m1 = get("1m", "5d")
    def open_(t):
        ny = pd.DatetimeIndex(t).tz_localize("Asia/Tokyo").tz_convert("America/New_York")
        return ~(((ny.day_of_week == 4) & (ny.hour >= 17)) | (ny.day_of_week == 5) | ((ny.day_of_week == 6) & (ny.hour < 17)))
    LAST["m1"] = m1[open_(m1.index)]
    return "JPY=X", h1[open_(h1.index)], LAST["m1"], HERE


def notify(title, msg):
    if not TOPIC:
        print("NTFY_TOPIC が未設定なので送りません"); return
    req = urllib.request.Request(f"https://ntfy.sh/{TOPIC}", data=msg.encode("utf-8"),
                                 headers={"Title": title.encode("utf-8"), "Priority": "high", "Tags": "chart_with_upwards_trend"})
    urllib.request.urlopen(req, timeout=20).read()


def main():
    Y.load_mt5 = load_yahoo
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    if "--test" in sys.argv:
        notify("ドル円 通知のテスト", "クラウドからの通知が届きました。これで設定は完了です。"); return
    r = Y.predict()
    h2 = r["H"].get(2)
    line = f"{r['T']:%m/%d %H:%M} {r['px']:.3f}円"
    if h2: line += f"  2時間: もみ{h2['p'][0]*100:.0f}% 上{h2['p'][1]*100:.0f}% 下{h2['p'][2]*100:.0f}%"
    sig = REC.load(SIG); n0 = len(sig); done0 = int(sig.pips.notna().sum())
    sig = REC.resolve(sig, LAST["m1"], r["T"])
    if r["stale"]:
        print(line, "（市場が閉まっている／データが古い）")
        if int(sig.pips.notna().sum()) != done0 or len(sig) != n0: sig.to_csv(SIG, index=False)
        print("成績:", REC.summary(sig)); return
    # 自信の強い向き（記録のみ。通知は抜け追随のときに一言添える）
    dirs = {}
    for k in (1, 2):
        h = r["H"].get(k)
        if not h: continue
        _, u, dd = h["raw"]; sk = (u - dd) / (u + dd)
        if abs(sk) >= Y.INFO["dir_thr"][str(k)]:
            dirs[k] = 1 if sk > 0 else -1
            if not REC.is_open(sig, f"dir{k}", r["T"]):
                sig = REC.add(sig, T=r["T"], kind=f"dir{k}", px=r["px"], w=round(h["w"], 2), dir=dirs[k], until=r["T"] + pd.Timedelta(hours=k), pips=np.nan, outcome="")
                line += f"  向き{k}h:{'上' if dirs[k] > 0 else '下'}"
    busy = pd.Timestamp(st["busy_until"]) if st.get("busy_until") else None
    if r["bo"] and (busy is None or r["T"] >= busy):
        b = r["bo"]; o = lambda x: f"{r['px'] + x * 0.01:.3f}"
        msg = (f"今 {r['px']:.3f}円（Yahoo）。{b['until']:%H:%M}まで\n"
               f"買い {o(b['e'])} まで上がったら（+{b['e']:.1f}pips）→ 利確 {o(b['e'] + b['B'])}\n"
               f"売り {o(-b['e'])} まで下がったら（−{b['e']:.1f}pips）→ 利確 {o(-b['e'] - b['B'])}\n"
               f"損切りは今の値段 {r['px']:.3f}。2時間のもみ {h2['p'][0]*100:.0f}%\n"
               f"クリック証券の値段とは0.5pipsほど違います。")
        if dirs:
            k = min(dirs); msg += f"\nモデルの向き：{'上' if dirs[k] > 0 else '下'}寄り（{k}時間先・自信強め）"
        notify("【抜け追随】ドル円", msg)
        sig = REC.add(sig, T=r["T"], kind="bo", px=r["px"], w=round(h2["w"], 2), dir=0, until=b["until"], pips=np.nan, outcome="")
        st["busy_until"] = str(b["until"]); st["last"] = str(r["T"])
        json.dump(st, open(STATE, "w"), ensure_ascii=False)
        line += "  → 通知しました"
    sig.to_csv(SIG, index=False)
    print(line); print("成績:", REC.summary(sig))


if __name__ == "__main__":
    main()
