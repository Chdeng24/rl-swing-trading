"""Setup embeddings in Postgres/pgvector for similarity retrieval (SPEC section 8).

    python -m agents.embed embed      [--setups data/setups.jsonl]        # embed raw_block, skip existing
    python -m agents.embed backfill   [--trades data/sim_trades.parquet]  # outcome_r + resolved_at from arm A
    python -m agents.embed all                                            # both, in that order

Table: setup_vectors(setup_id PK, ticker, posted_at, text, embedding vector(D), outcome_r, resolved_at).
`resolved_at` = exit_time for filled trades, else the 16:00 ET close of trade_date (order expired).
`outcome_r` stays NULL for unfilled orders: there is no R to learn from, but the row is still resolved.

`find_similar(setup_id, as_of)` is the point-in-time query behind the context agent's
find_similar_setups tool: only rows with resolved_at < as_of are candidates.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from pgvector.psycopg import register_vector

from common.config import DATA_DIR, settings
from common.io import read_models
from common.llm import embed
from common.schemas import Setup
from market import calendar as cal

log = logging.getLogger(__name__)

TABLE = "setup_vectors"
BATCH = 32
TOP_K = 10
MIN_HISTORY = 5


def connect(url: str | None = None) -> psycopg.Connection:
    conn = psycopg.connect(url or settings.database_url, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def ensure_table(conn: psycopg.Connection, table: str = TABLE, dim: int | None = None) -> None:
    dim = dim or settings.nvidia_embed_dim
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {table} (
            setup_id    text PRIMARY KEY,
            ticker      text NOT NULL,
            posted_at   timestamptz NOT NULL,
            text        text NOT NULL,
            embedding   vector({dim}) NOT NULL,
            outcome_r   double precision NULL,
            resolved_at timestamptz NULL
        )""")
    conn.execute(f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} USING hnsw (embedding vector_cosine_ops)")
    conn.execute(f"CREATE INDEX IF NOT EXISTS {table}_resolved ON {table} (resolved_at)")


def embedded_ids(conn: psycopg.Connection, table: str = TABLE) -> set[str]:
    return {r[0] for r in conn.execute(f"SELECT setup_id FROM {table}")}


async def embed_setups(setups: list[Setup], conn: psycopg.Connection, table: str = TABLE) -> int:
    """Embed raw_block (input_type=passage) for setups not yet in the table. Returns rows inserted."""
    done = embedded_ids(conn, table)
    todo = [s for s in setups if s.setup_id not in done]
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    vecs = await asyncio.gather(*(embed([s.raw_block for s in b], input_type="passage") for b in batches))
    n = 0
    for b, vs in zip(batches, vecs):
        with conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {table} (setup_id, ticker, posted_at, text, embedding) VALUES (%s,%s,%s,%s,%s) "
                "ON CONFLICT (setup_id) DO NOTHING",
                [(s.setup_id, s.ticker, s.posted_at, s.raw_block, np.asarray(v, dtype=np.float32))
                 for s, v in zip(b, vs)],
            )
        n += len(b)
    return n


def prune_missing(setups: list[Setup], conn: psycopg.Connection, table: str = TABLE) -> int:
    """Delete rows whose setup_id is no longer in setups.jsonl (e.g. a post dropped as a duplicate), so
    stale setups never show up as similar-setup history."""
    keep = [s.setup_id for s in setups]
    cur = conn.execute(f"DELETE FROM {table} WHERE NOT (setup_id = ANY(%s))", (keep,))
    return cur.rowcount


def backfill_outcomes(trades: pd.DataFrame, conn: psycopg.Connection, table: str = TABLE) -> int:
    """Write outcome_r / resolved_at from arm A's simulated trades."""
    rows = []
    for t in trades.itertuples():
        if t.filled and pd.notna(t.exit_time):
            resolved = pd.Timestamp(t.exit_time).to_pydatetime()
            r = None if pd.isna(t.r_multiple) else float(t.r_multiple)
        else:  # never filled: the order expired at trade_date's close
            td = pd.Timestamp(t.trade_date).date()
            resolved, r = cal.session(td).close, None
        if resolved.tzinfo is None:
            resolved = resolved.replace(tzinfo=timezone.utc)
        rows.append((r, resolved, t.setup_id))
    with conn.cursor() as cur:
        cur.executemany(f"UPDATE {table} SET outcome_r = %s, resolved_at = %s WHERE setup_id = %s", rows)
    return len(rows)


def find_similar(setup_id: str, as_of: datetime, conn: psycopg.Connection, table: str = TABLE,
                 k: int = TOP_K) -> dict:
    """Top-k nearest past setups (cosine distance on the stored embedding) that were resolved strictly
    before as_of, excluding the setup itself. Stats use the filled ones (outcome_r not null)."""
    if as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")
    row = conn.execute(f"SELECT embedding FROM {table} WHERE setup_id = %s", (setup_id,)).fetchone()
    if row is None:
        return {"setup_id": setup_id, "error": "setup not embedded", "count": 0, "mean_r": None,
                "win_rate": None, "insufficient_history": True}
    hits = conn.execute(
        f"""SELECT setup_id, ticker, outcome_r, resolved_at, embedding <=> %s AS dist
            FROM {table}
            WHERE resolved_at < %s AND setup_id <> %s
            ORDER BY embedding <=> %s
            LIMIT %s""",
        (row[0], as_of, setup_id, row[0], k),
    ).fetchall()
    rs = [h[2] for h in hits if h[2] is not None]
    count = len(rs)
    return {
        "setup_id": setup_id,
        "as_of": as_of.isoformat(),
        "neighbors": len(hits),
        "unfilled_neighbors": len(hits) - count,
        "count": count,
        "mean_r": round(float(np.mean(rs)), 4) if rs else None,
        "win_rate": round(float(np.mean([r > 0 for r in rs])), 4) if rs else None,
        "mean_distance": round(float(np.mean([h[4] for h in hits])), 4) if hits else None,
        "examples": [{"ticker": h[1], "outcome_r": None if h[2] is None else round(h[2], 3),
                      "resolved_at": h[3].isoformat()} for h in hits[:5]],
        "insufficient_history": count < MIN_HISTORY,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["embed", "backfill", "all"])
    ap.add_argument("--setups", type=Path, default=DATA_DIR / "setups.jsonl")
    ap.add_argument("--trades", type=Path, default=DATA_DIR / "sim_trades.parquet")
    a = ap.parse_args()

    conn = connect()
    ensure_table(conn)
    if a.cmd in ("embed", "all"):
        setups = read_models(a.setups, Setup)
        if pruned := prune_missing(setups, conn):
            log.info("pruned %d rows no longer in %s", pruned, a.setups)
        n = asyncio.run(embed_setups(setups, conn))
        log.info("embedded %d new setups (%d total in %s)", n, len(embedded_ids(conn)), TABLE)
    if a.cmd in ("backfill", "all"):
        trades = pd.read_parquet(a.trades)
        n = backfill_outcomes(trades, conn)
        stats = conn.execute(f"SELECT count(*), count(resolved_at), count(outcome_r) FROM {TABLE}").fetchone()
        log.info("backfilled %d trades; table rows=%d resolved=%d with_r=%d", n, *stats)


if __name__ == "__main__":
    main()
