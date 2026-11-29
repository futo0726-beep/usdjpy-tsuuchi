# -*- coding: utf-8 -*-
"""ドル円 抜け追随の通知（クラウド版）。GitHub Actions で10分ごとに動き、条件を満たしたら ntfy でスマホに通知する。
値段は Yahoo Finance（JPY=X）。モデルと計算は予想ページ・PC版と同じ。売買は一切しない。"""
import os, sys, json, urllib.request
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import yosou3 as Y

STATE = os.path.join(HERE, "state.json")
TOPIC = os.environ.get("NTFY_TOPIC", "")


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
    return "JPY=X", h1[open_(h1.index)], m1[open_(m1.index)], HERE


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
    if r["stale"]:
        print(line, "（市場が閉まっている／データが古い）"); return
    busy = pd.Timestamp(st["busy_until"]) if st.get("busy_until") else None
    if r["bo"] and (busy is None or r["T"] >= busy):
        b = r["bo"]; o = lambda x: f"{r['px'] + x * 0.01:.3f}"
        msg = (f"今 {r['px']:.3f}円（Yahoo）。{b['until']:%H:%M}まで\n"
               f"買い {o(b['e'])} まで上がったら（+{b['e']:.1f}pips）→ 利確 {o(b['e'] + b['B'])}\n"
               f"売り {o(-b['e'])} まで下がったら（−{b['e']:.1f}pips）→ 利確 {o(-b['e'] - b['B'])}\n"
               f"損切りは今の値段 {r['px']:.3f}。2時間のもみ {h2['p'][0]*100:.0f}%\n"
               f"クリック証券の値段とは0.5pipsほど違います。")
        notify("【抜け追随】ドル円", msg)
        st["busy_until"] = str(b["until"]); st["last"] = str(r["T"])
        json.dump(st, open(STATE, "w"), ensure_ascii=False)
        line += "  → 通知しました"
    print(line)


if __name__ == "__main__":
    main()
