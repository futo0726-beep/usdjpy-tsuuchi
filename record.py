# -*- coding: utf-8 -*-
"""合図の記録と答え合わせ。signals.csv に1行ずつ残し、時間がたったら1分足で損益(pips、スプレッド0.2込み)を判定する。
kind: bo = 抜け追随（2時間）／dir1・dir2 = 自信の強い向き（1・2時間先）"""
import os
import numpy as np, pandas as pd
COLS = ["T", "kind", "px", "w", "dir", "until", "pips", "outcome"]
COST = 0.2


def load(path):
    if os.path.exists(path):
        d = pd.read_csv(path, dtype={"outcome": str})
        for c in ("T", "until"):
            d[c] = pd.to_datetime(d[c])
        return d
    return pd.DataFrame(columns=COLS)


def add(d, **row):
    return pd.concat([d, pd.DataFrame([row], columns=COLS)], ignore_index=True)


def is_open(d, kind, T):
    x = d[(d.kind == kind)]
    return len(x) > 0 and pd.Timestamp(x.until.max()) > T


def _bo(seg, px, B):
    up, dn = px + B / 2, px - B / 2
    for i in range(len(seg)):
        hu, hd = seg.h.iat[i] >= up, seg.l.iat[i] <= dn
        if hu and hd: return -B / 2 / 0.01 - COST, "両方同時（損切り扱い）"
        if hu or hd:
            d = 1 if hu else -1; e = up if hu else dn; tp = e + d * B
            for j in range(i + 1, len(seg)):
                if (seg.l.iat[j] <= px) if d > 0 else (seg.h.iat[j] >= px): return d * (px - e) / 0.01 - COST, "損切り"
                if (seg.h.iat[j] >= tp) if d > 0 else (seg.l.iat[j] <= tp): return d * (tp - e) / 0.01 - COST, "利確"
            return d * (seg.c.iat[-1] - e) / 0.01 - COST, "時間で決済"
    return 0.0, "入らず"


def _dir(seg, px, w, d):
    up, dn = px + w, px - w
    for i in range(len(seg)):
        hu, hd = seg.h.iat[i] >= up, seg.l.iat[i] <= dn
        if hu and hd: return -w / 0.01 - COST, "両方同時（外れ扱い）"
        if hu: return (w if d > 0 else -w) / 0.01 - COST, "上に抜けた"
        if hd: return (w if d < 0 else -w) / 0.01 - COST, "下に抜けた"
    return d * (seg.c.iat[-1] - px) / 0.01 - COST, "もみ（時間で決済）"


def resolve(d, m1, now):
    for i in d.index[d.pips.isna() & (d.until <= now)]:
        r = d.loc[i]; seg = m1[(m1.index >= r["T"]) & (m1.index < r["until"])]
        hours = (r["until"] - r["T"]) / pd.Timedelta(hours=1)
        if len(m1) == 0 or m1.index[0] > r["T"] or len(seg) < 40 * hours:
            if now - r["until"] > pd.Timedelta(days=4): d.loc[i, "outcome"] = "判定できず（データ不足）"; d.loc[i, "pips"] = np.nan
            continue
        w = float(r["w"]) * 0.01
        p, o = _bo(seg, float(r["px"]), w) if r["kind"] == "bo" else _dir(seg, float(r["px"]), w, int(r["dir"]))
        d.loc[i, "pips"] = round(p, 1); d.loc[i, "outcome"] = o
    return d


def summary(d):
    out = []
    for k, nm in (("bo", "抜け追随"), ("dir1", "向き1時間"), ("dir2", "向き2時間")):
        x = d[(d.kind == k) & d.pips.notna() & (d.outcome != "入らず")]
        if len(x): out.append(f"{nm}: {len(x)}回 合計{x.pips.sum():+.1f}pips 平均{x.pips.mean():+.2f} 勝ち{(x.pips > 0).sum()}")
    return " ／ ".join(out) or "まだ答え合わせできた合図はありません"
