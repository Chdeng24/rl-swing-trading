# Ingest notes (discovery findings, 2026-10-21)

## Handle
- `TraderTVLive` is **wrong**: `from:TraderTVLive #STICKYNOTE` returns 0 tweets.
  TraderTVLive and ttvresearch are only @-mentioned at the bottom of each note.
- Searching `#STICKYNOTE` alone shows the notes are posted by **`tradertvshawn`**.
  The rest of the hashtag is spam (sticky-note product accounts). `.env` now has
  `TWEET_QUERY_HANDLE=tradertvshawn`.

## Full text: no truncation
- `advanced_search` returns the full long-form post in `text` (1,100–2,600 chars for recent
  notes, every setup through the trailing hashtags). `displayTextRange` only covers the first
  ~276 chars (the "show more" preview); ignore it. `/twitter/tweets?tweet_ids=` was not needed.
- Fields used: `id`, `text`, `createdAt` (`Wed Oct 21 12:16:41 +0000 2026`), `url`,
  `author.userName`, `isReply`, `inReplyToId`, `retweeted_tweet`. `entities.symbols` also lists
  cashtags, but we regex the text instead.

## What counts as a note
`from:tradertvshawn #STICKYNOTE` also returns many recaps ("🫡 Trade #2 off the #stickynote ...",
replies to followers). The header format changed many times:

| period | header example |
|---|---|
| 2024 | `#StickyNOTE 📝 **#FOMC Day Trades**`, `#StickyNOTE for Today's Trading` |
| 2025 | `🔥 #Stickynote for CPI Day!`, `🚨 TraderTV Live #Stickynote 🚨`, `Here's my🔥 #stickynote for June 4th, 2025` |
| 2026 H1 | `🔥 Here's is my🔥 #stickynote for April 15, 2026`, `🚨 June 30, 2026 Market Pulse 🔥` |
| 2026 Aug | `Daily #Stickynote - August 11, 2026 📈🔥` |
| 2026 Sep | `🚨 #STICKYNOTE — MORNING MARKET STICKY NOTE 🚨` |
| 2026 Oct | `#STICKYNOTE — OCT 21 📌` with `SO WHAT'S THE TRADE? / Bias / Trigger / Risk` blocks |

So `ingest/fetch.py:is_note` classifies by shape, not by header: author matches, not a
reply/retweet, ≥300 chars, contains #STICKYNOTE, ≥2 distinct cashtags, ≥2 direction words
(LONG/SHORT/FADE/Bias:). Recaps are under ~200 chars. Every borderline post (300–600 chars) I
checked by hand was a real note.

Older formats use shorthand: `SS` = short sell, `L` = long, and "watch for a break" with no
direction. Only the October 2026 format has explicit Trigger/Risk lines. For older posts the
parser uses the description as `trigger_text`, and `risk_text` is often empty.

## Volume and cost (first 400-post pass; see "Full history" below for the current set)
- About one note per trading day in 2025–2026, sparser in mid/late 2024 (4–10 per month).
  The newest 400 notes span **2024-05-14 .. 2026-10-21** (31 thirty-day chunks).
- The full walk cost 99 API calls and 1,127 tweets billed, about **$0.17**.
- One day (2025-08-13) has two notes; both are kept.

## Data-quality caveats for downstream stages
- **trade_date**: SPEC section 5 says a post after 09:30 ET applies to the next session. A few
  notes are posted after the open (e.g. 10:06 ET), so their setups shift to the next session
  even though the author meant the same day. `parse.py` logs the count.
- **Duplicate ticker in one post**: e.g. `$AAPL — 331 LONG / 337 SHORT`. The setup_id is
  `{post_id}:{ticker}` as specified. When one post has the same ticker with *both* biases, the
  setup_id becomes `{post_id}:{ticker}:{bias}`. If the same ticker and bias appear twice, only
  the first is kept.
- **Tradability uses today's Alpaca asset list.** Names delisted since the post are dropped,
  which adds mild survivorship bias. Dropped tickers are listed in `data/ingest/dropped_tickers.json`.
- Setups with no price level or no direction ("$CRCL – Watching this for tomorrow") are skipped
  by the parser.

## Files
- `data/ingest/tweets.jsonl`: every tweet returned by search (slimmed), the resume cache
- `data/ingest/state.json`: finished chunks plus call/billing counters
- `data/raw_posts.jsonl`: the newest 400 notes (RawPost)
- `data/ingest/parsed_posts.jsonl`: per-post parse status (resume plus failure log)
- `data/ingest/setups_all.jsonl`: every parsed setup before the tradability filter
- `data/setups.jsonl`: tradable setups (Setup)

## Full history (2026-10-21 13:55, by user request relayed via rl-swing-trading-69)
- `python -m ingest.fetch --target 100000 --since 2021-01-01` walks back through every chunk.
  `--since` disables the stop after 3 empty chunks, since pre-2023 months can have no text notes.
  Total cost was 238 calls and 2,688 tweets billed, about $0.40.
- **604 notes, 2021-10-21 .. 2026-10-21.** Per year: 2021 1, 2022 14, 2023 108, 2024 138,
  2025 187, 2026 156. (SPEC section 4 still says the newest 400; this goes beyond it on purpose.)
- One note per ET day (`fetch.one_per_et_day`): only 2025-08-13 had two. The later one,
  1955617267778986343, is dropped and logged; 1955617198245851439 is kept.
- The 300-char minimum stays. 68 rejected 2022-era posts are 250–299 chars: 280-limit teasers
  whose actual note is the attached image (cut off mid-list, ending in a t.co link), or recaps.
  Their text doesn't hold the full setups, so they are skipped.
- `Setup.setups_in_post` (SPEC section 5) is set in `to_setups`, and `filter_tradable` recounts it
  per post, so rows parsed before the field existed get the right value.

## Parse results (2026-10-21 14:03): complete, 604/604 posts
- Models: 9 posts on glm-5.3-flash, 329 on deepseek-v4.1-flash, 62 on nemotron-3-ultra. The 205
  new posts ran on the LLM_POOL from rl-swing-trading-69 (nemotron-3-ultra,
  nemotron-3.5-super-vl, muse-glimmer-30b). Two posts came back empty (bad JSON twice, and an
  empty list for a post with a clear SIVB short), so I re-ran them with
  `--redo-empty --model nvidia/nemotron-3.5-super-vl-120b-a12b`, which also gives them a fresh
  cache key. Note: the llm.py cache key uses NVIDIA_MODEL, not the pool model that answered, so
  a plain rerun replays cached answers.
- **2,419 tradable setups: 1,617 long / 802 short.** trade_date runs 2021-10-21 .. 2026-10-21, and
  every post contributes at least one setup. 25 setups were dropped as non-tradable: SPX is an
  index, and the rest are delisted, renamed or inactive (BBBY, FFIE, FNMA, FRC, FSR, HOTH, IRBT,
  PACW, RIDE, SIVB, SIVBQ, SQ, YELL, plus AREB, LYRA, MLGO).
  Survivorship is a real effect here: the 2023 bank-failure shorts (SIVB, FRC, PACW) and SQ (now
  XYZ) are gone.
- 6 posts kept a validation error after their retry. In every case the model emitted a row with
  no price level (e.g. "$TSLA, should be a SS here", "$WYNN … LONG here"); that row is rejected and
  the post's other setups are kept. 40 posts needed a retry.
- Checks: setup_ids are unique; every ticker appears in its post; every raw_block matches its post
  after normalizing quotes and emoji (Ultra and the pool normalize them, DeepSeek copied verbatim);
  setups_in_post is filled for every row.
- `risk_text` is empty for most setups, because only the Oct 2026 format has a Risk line.
- **Re-running the parse:** `.env` LLM_POOL now holds every tool-capable model (for the context
  agent), including glm-5.3 (48% parse agreement) and step-5-preview (20%). For any parse rerun,
  pin `--model nvidia/nemotron-3.5-super-vl-120b-a12b`, or set
  `LLM_POOL=nvidia/nemotron-3-ultra-550b-a55b,nvidia/nemotron-3.5-super-vl-120b-a12b,meta/muse-glimmer-30b`
  for that run only.
- The tradability check uses the Alpaca raw-dict client, because alpaca-py's `Asset` model rejects
  `class: us_index`. Only `us_equity` + active + tradable is kept.
