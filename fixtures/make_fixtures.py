"""Regenerate every fixture file. Deterministic: `python -m fixtures.make_fixtures`.

One #STICKYNOTE post (2026-10-19, 08:03 ET) with five setups, each scripted to exercise one simulator path:
    INTC  long  -> fills on the dip, hits target same day           (exit_reason=target)
    DRAM  long  -> never trades through the entry                   (not_filled)
    AMZN  long  -> fills, chops between stop and target for 5 days  (max_hold)
    SPCX  long  -> fills, next session gaps open below the stop     (stop, gap_fill=True)
    SNAP  short -> invented; rallies into the zone, then fades      (target)

Minute bars are synthetic: piecewise-linear waypoints plus small seeded noise, kept well clear of the
key levels so each outcome is unambiguous. The prior session and premarket bars of trade_date are included;
premarket bars must be dropped by consumers (regular session only, SPEC section 9).

sim_trades.* comes from `reference_sim` below, a minimal reading of SPEC section 9. It is the expected
answer for these fixtures, not the production simulator (that lives in sim/).
"""
from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from common.config import FIXTURES_DIR
from common.io import write_jsonl
from common.schemas import CompiledRule, ContextAssessment, RawPost, Setup, SimTrade

ET = ZoneInfo("America/New_York")
TICK = 0.01
TP_PCT, SL_PCT = 0.01, 0.05
STOP_SLIPPAGE_BPS = 5.0
COST_BPS_PER_SIDE = 1.0
MAX_HOLD_SESSIONS = 5

TRADE_DATE = date(2026, 10, 19)
PRIOR_DATE = date(2026, 10, 16)
SESSIONS = [date(2026, 10, d) for d in (19, 20, 21, 22, 23, 26)]  # trade_date + next 5
POST_ID = "1979912345678901234"
POSTED_AT = datetime(2026, 10, 19, 12, 3, tzinfo=timezone.utc)  # 08:03 ET, before the open

BLOCKS = {
    "INTC": """$INTC — 91–92 LONG AREA
Upgraded at JPMorgan and now roughly 36% off the recent move/highs. Looking to buy the dip today.
SO WHAT'S THE TRADE?
Bias: Long
Trigger: Buyers defend 91–92 and the stock starts reclaiming intraday momentum.
Risk: Clean loss of the zone.""",
    "DRAM": """$DRAM — 38.00–38.50 LONG AREA
Memory pricing keeps ripping and the group is leading. Want it on a pullback into Thursday's breakout level.
SO WHAT'S THE TRADE?
Bias: Long
Trigger: Pullback into 38.00–38.50 holds and reclaims VWAP.
Risk: Back below 38 and the breakout failed.""",
    "AMZN": """$AMZN — 228–230 LONG AREA
AWS re:Invent preview notes are bullish and the stock is basing above the 50-day. Earnings next week.
SO WHAT'S THE TRADE?
Bias: Long
Trigger: Holds 228–230 on any early flush and builds a higher low.
Risk: Loss of Friday's low.""",
    "SPCX": """$SPCX — 142–144 LONG AREA
Post-IPO consolidation after the launch-cadence update. Big round number 140 below.
SO WHAT'S THE TRADE?
Bias: Long
Trigger: Buyers step in at 142–144 and it holds above the opening range low.
Risk: Under 140.""",
    "SNAP": """$SNAP — 8.40–8.60 SHORT AREA
Downgraded at Morgan Stanley on ad-share losses; any bounce into the gap is for sale.
SO WHAT'S THE TRADE?
Bias: Short
Trigger: Rejection from 8.40–8.60 and it loses the premarket low.
Risk: Reclaim of 8.75.""",
}

META = {  # ticker: bias, zone, catalysts, tweet risk level, prior close
    "INTC": dict(bias="long", zone=(91.0, 92.0), catalysts=["JPMorgan upgrade"], risk_level=91.0, prior_close=93.40),
    "DRAM": dict(bias="long", zone=(38.0, 38.5), catalysts=["memory pricing strength"], risk_level=38.0, prior_close=40.20),
    "AMZN": dict(bias="long", zone=(228.0, 230.0), catalysts=["AWS preview notes", "earnings next week"], risk_level=227.10, prior_close=233.00),
    "SPCX": dict(bias="long", zone=(142.0, 144.0), catalysts=["launch-cadence update"], risk_level=140.0, prior_close=146.50),
    "SNAP": dict(bias="short", zone=(8.40, 8.60), catalysts=["Morgan Stanley downgrade"], risk_level=8.75, prior_close=8.10),
}

# Price waypoints per session: list of (minute_from_open, price). 390 regular-session minutes.
PATHS = {
    "INTC": {
        PRIOR_DATE: [(0, 94.8), (120, 95.1), (300, 92.3), (389, 93.4)],
        TRADE_DATE: [(0, 93.0), (45, 91.6), (120, 92.2), (240, 93.5), (389, 93.6)],
        **{d: [(0, 93.6), (200, 94.2), (389, 94.0)] for d in SESSIONS[1:]},
    },
    "DRAM": {
        PRIOR_DATE: [(0, 39.1), (200, 40.4), (389, 40.2)],
        TRADE_DATE: [(0, 40.6), (90, 39.6), (250, 41.0), (389, 40.9)],
        **{d: [(0, 41.0), (389, 41.3)] for d in SESSIONS[1:]},
    },
    "AMZN": {
        PRIOR_DATE: [(0, 231.5), (100, 227.1), (389, 233.0)],
        TRADE_DATE: [(0, 232.0), (60, 229.2), (200, 230.0), (389, 230.5)],
        SESSIONS[1]: [(0, 230.4), (150, 226.5), (389, 228.0)],
        SESSIONS[2]: [(0, 228.2), (200, 231.6), (389, 230.9)],
        SESSIONS[3]: [(0, 230.6), (150, 227.0), (389, 229.4)],
        SESSIONS[4]: [(0, 229.5), (200, 231.5), (389, 230.2)],
        SESSIONS[5]: [(0, 230.0), (180, 228.0), (389, 229.10)],
    },
    "SPCX": {
        PRIOR_DATE: [(0, 149.0), (200, 145.5), (389, 146.5)],
        TRADE_DATE: [(0, 145.8), (90, 143.0), (200, 144.6), (389, 141.0)],
        SESSIONS[1]: [(0, 135.5), (200, 133.0), (389, 134.0)],
        **{d: [(0, 134.0), (389, 135.0)] for d in SESSIONS[2:]},
    },
    "SNAP": {
        PRIOR_DATE: [(0, 8.60), (200, 8.25), (389, 8.10)],
        TRADE_DATE: [(0, 8.18), (60, 8.55), (180, 8.36), (300, 8.20), (389, 8.24)],
        **{d: [(0, 8.24), (389, 8.15)] for d in SESSIONS[1:]},
    },
}
PREMARKET = {"INTC": 92.9, "DRAM": 40.5, "AMZN": 232.2, "SPCX": 145.9, "SNAP": 8.20}

CONTEXT = {
    "INTC": (0.72, [], "Fresh JPMorgan upgrade, dip into zone after a 36% pullback; no earnings this week.",
             ["get_earnings", "get_news", "get_daily_context", "find_similar_setups"]),
    "DRAM": (0.55, ["gap_extended"], "Opened ~1% above prior close, extended from zone; catalyst is sector-wide, not stock-specific.",
             ["get_daily_context", "get_news"]),
    "AMZN": (0.48, [], "Basing above 50-day; earnings fall just outside the 1-day window but inside the hold period.",
             ["get_earnings", "get_daily_context", "find_similar_setups"]),
    "SPCX": (0.31, ["earnings_within_hold", "insufficient_history"], "Recent IPO with thin history; earnings tomorrow pre-market raise gap risk.",
             ["get_earnings", "find_similar_setups", "get_daily_context"]),
    "SNAP": (0.60, ["insufficient_history"], "Same-day downgrade supports short bias; too few prior short setups to calibrate.",
             ["get_news", "get_daily_context", "find_similar_setups"]),
}


def session_open(d: date) -> datetime:
    return datetime.combine(d, time(9, 30), ET).astimezone(timezone.utc)


def make_bars(ticker: str, d: date, rng: np.random.Generator, premarket: bool) -> pd.DataFrame:
    pts = PATHS[ticker][d]
    xs, ys = zip(*pts)
    minutes = np.arange(390)
    path = np.interp(minutes, xs, ys)
    scale = path[0] * 0.0004
    closes = path + rng.normal(0, scale * 0.3, 390)
    closes[[x for x in xs]] = ys  # pin waypoints exactly so extremes are controlled
    opens = np.r_[ys[0], closes[:-1]]
    wick = np.abs(rng.normal(0, scale * 0.3, (2, 390)))
    highs = np.maximum(opens, closes) + wick[0]
    lows = np.minimum(opens, closes) - wick[1]
    ts = [session_open(d) + timedelta(minutes=int(m)) for m in minutes]
    df = pd.DataFrame({"timestamp": ts, "open": opens, "high": highs, "low": lows, "close": closes})

    if premarket:  # 08:00–09:29 ET, flat near PREMARKET price; consumers must filter these out
        p = PREMARKET[ticker]
        pm_ts = [session_open(d) - timedelta(minutes=90 - i) for i in range(90)]
        pm = pd.DataFrame({"timestamp": pm_ts, "open": p, "high": p * 1.001, "low": p * 0.999, "close": p})
        df = pd.concat([pm, df], ignore_index=True)

    for c in ("open", "high", "low", "close"):
        df[c] = df[c].round(2)
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    n = len(df)
    df["volume"] = rng.integers(2_000, 60_000, n).astype("int64")
    df.loc[df["timestamp"] < session_open(d), "volume"] //= 20
    df["trade_count"] = (df["volume"] // 90).astype("int64")
    df["vwap"] = ((df["high"] + df["low"] + df["close"]) / 3).round(4)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def compile_rule(s: Setup) -> CompiledRule:
    if s.bias == "long":
        entry = s.zone_high
        stop, target = round(entry * (1 - SL_PCT), 2), round(entry * (1 + TP_PCT), 2)
        unencoded = [s.trigger_text]
    else:
        entry = s.zone_low
        stop, target = round(entry * (1 + SL_PCT), 2), round(entry * (1 - TP_PCT), 2)
        unencoded = [s.trigger_text]
    return CompiledRule(setup_id=s.setup_id, status="ok", entry_limit=entry, stop=stop, target=target,
                        unencoded_conditions=unencoded, attempts=1, errors=[])


def regular(df: pd.DataFrame, d: date) -> pd.DataFrame:
    o = session_open(d)
    return df[(df["timestamp"] >= o) & (df["timestamp"] < o + timedelta(minutes=390))].reset_index(drop=True)


def reference_sim(s: Setup, r: CompiledRule, bars: dict[date, pd.DataFrame], feats: dict) -> SimTrade:
    long = s.bias == "long"
    sgn = 1 if long else -1
    L, S, T = r.entry_limit, r.stop, r.target
    base = dict(setup_id=s.setup_id, trade_date=s.trade_date, stop_px=S, target_px=T, features=feats)

    day0 = regular(bars[SESSIONS[0]], SESSIONS[0])
    entry_i = None
    for i, b in day0.iterrows():
        if (long and b.low <= L - TICK) or (not long and b.high >= L + TICK):
            entry_i, entry_px = i, (min(L, b.open) if long else max(L, b.open))
            entry_time = b.timestamp
            break
    if entry_i is None:
        return SimTrade(**base, filled=False, exit_reason="not_filled")
    feats["minutes_from_open_to_fill"] = int(entry_i)

    def stop_hit(b):
        return b.low <= S if long else b.high >= S

    def target_hit(b):
        return b.high >= T + TICK if long else b.low <= T - TICK

    def stop_fill(b):
        px = min(S, b.open) if long else max(S, b.open)
        return px * (1 - sgn * STOP_SLIPPAGE_BPS / 1e4)

    def target_fill(b):
        return max(T, b.open) if long else min(T, b.open)

    exit_ = None
    for k, d in enumerate(SESSIONS):
        day = regular(bars[d], d)
        start = entry_i if k == 0 else 0
        for i in range(start, len(day)):
            b = day.iloc[i]
            first_of_session = k > 0 and i == 0
            if k == 0 and i == entry_i:  # entry bar: only the stop is checked
                if stop_hit(b):
                    exit_ = (b.timestamp, stop_fill(b), "stop", False)
            elif stop_hit(b):  # same bar stop+target -> stop
                gap = first_of_session and (b.open <= S if long else b.open >= S)
                exit_ = (b.timestamp, stop_fill(b), "stop", gap)
            elif target_hit(b):
                gap = first_of_session and (b.open >= T if long else b.open <= T)
                exit_ = (b.timestamp, target_fill(b), "target", gap)
            if exit_:
                break
        if exit_:
            break
        if k == MAX_HOLD_SESSIONS:
            last = day.iloc[-1]
            exit_ = (last.timestamp, last.close, "max_hold", False)
    exit_time, exit_px, reason, gap_fill = exit_
    risk = abs(entry_px - S)
    costs = (entry_px + exit_px) * COST_BPS_PER_SIDE / 1e4
    r_mult = (sgn * (exit_px - entry_px) - costs) / risk
    return SimTrade(**base, filled=True, entry_time=entry_time, entry_px=round(entry_px, 4),
                    exit_time=exit_time, exit_px=round(exit_px, 4), exit_reason=reason,
                    gap_fill=gap_fill, r_multiple=round(r_mult, 4))


def main() -> None:
    rng = np.random.default_rng(19)
    out = FIXTURES_DIR

    text = "#STICKYNOTE Monday premarket — here's what's on the radar.\n\n" + "\n\n".join(BLOCKS.values())
    post = RawPost(post_id=POST_ID, posted_at=POSTED_AT, text=text, author="TraderTVLive",
                   url=f"https://x.com/TraderTVLive/status/{POST_ID}")

    setups, rules, ctxs, trades = [], [], [], []
    all_bars: dict[str, dict[date, pd.DataFrame]] = {}
    for tkr, m in META.items():
        s = Setup(setup_id=f"{POST_ID}:{tkr}", post_id=POST_ID, posted_at=POSTED_AT, trade_date=TRADE_DATE,
                  ticker=tkr, bias=m["bias"], zone_low=m["zone"][0], zone_high=m["zone"][1],
                  trigger_text=BLOCKS[tkr].split("Trigger: ")[1].split("\n")[0],
                  risk_text=BLOCKS[tkr].split("Risk: ")[1].split("\n")[0],
                  catalysts=m["catalysts"], raw_block=BLOCKS[tkr])
        r = compile_rule(s)
        conv, flags, why, tools = CONTEXT[tkr]
        c = ContextAssessment(setup_id=s.setup_id, conviction=conv, flags=flags, rationale=why, tools_called=tools)

        bars = {d: make_bars(tkr, d, rng, premarket=(d == TRADE_DATE)) for d in [PRIOR_DATE, *SESSIONS]}
        all_bars[tkr] = bars
        tdir = out / "bars" / tkr
        tdir.mkdir(parents=True, exist_ok=True)
        for d, df in bars.items():
            df.to_parquet(tdir / f"{d.isoformat()}.parquet", index=False)

        prior = regular(bars[PRIOR_DATE], PRIOR_DATE)
        day0 = regular(bars[TRADE_DATE], TRADE_DATE)
        atr = float((prior["high"].max() - prior["low"].min()))
        feats = {
            "stop_dist_pct": SL_PCT,
            "tweet_stop_dist_pct": round(abs(r.entry_limit - m["risk_level"]) / r.entry_limit, 5),
            "atr_pct": round(atr / m["prior_close"], 5),
            "gap_pct": round(day0["open"].iloc[0] / m["prior_close"] - 1, 5),
            "rel_volume": round(float(day0["volume"].sum() / prior["volume"].sum()), 3),
            "minutes_from_open_to_fill": None,
            "earnings_within_hold": tkr in {"AMZN", "SPCX"},
        }
        setups.append(s); rules.append(r); ctxs.append(c)
        trades.append(reference_sim(s, r, bars, feats))

    write_jsonl(out / "raw_posts.jsonl", [post])
    write_jsonl(out / "setups.jsonl", setups)
    write_jsonl(out / "rules.jsonl", rules)
    write_jsonl(out / "context.jsonl", ctxs)
    write_jsonl(out / "sim_trades.jsonl", trades)
    df = pd.DataFrame([t.model_dump() for t in trades])
    df["features"] = df["features"].map(json.dumps)  # JSON string column: stable schema across rows
    df.to_parquet(out / "sim_trades.parquet", index=False)

    # 30 daily bars ending at the prior session, for ATR / 20-day trend (market/ downloads the real ones)
    daily_dir = out / "bars" / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)
    days = pd.bdate_range(end=pd.Timestamp(PRIOR_DATE), periods=30)
    for tkr, m in META.items():
        c = m["prior_close"] * np.exp(np.cumsum(rng.normal(0, 0.015, 30))[::-1] * -1)
        c = c / c[-1] * m["prior_close"]
        o = np.r_[c[0], c[:-1]]
        dd = pd.DataFrame({"timestamp": pd.to_datetime(days).tz_localize(ET).tz_convert("UTC"),
                           "open": o, "close": c})
        dd["high"] = np.maximum(dd.open, dd.close) * (1 + np.abs(rng.normal(0, 0.008, 30)))
        dd["low"] = np.minimum(dd.open, dd.close) * (1 - np.abs(rng.normal(0, 0.008, 30)))
        dd["volume"] = rng.integers(5_000_000, 40_000_000, 30)
        dd[["open", "high", "low", "close"]] = dd[["open", "high", "low", "close"]].round(2)
        dd.to_parquet(daily_dir / f"{tkr}.parquet", index=False)

    for t in trades:
        print(f"{t.setup_id.split(':')[1]:5} {t.exit_reason:10} filled={t.filled!s:5} gap={t.gap_fill!s:5} "
              f"entry={t.entry_px} exit={t.exit_px} R={t.r_multiple}")


if __name__ == "__main__":
    main()
