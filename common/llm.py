"""NVIDIA build (OpenAI-compatible) client: concurrency + rate limit, backoff, temperature 0, disk cache.

Usage:
    msg = await chat(messages, tools=TOOLS)       # -> {"content": str|None, "tool_calls": [...]}
    vecs = await embed(["text"], input_type="passage")
    chat_sync(...) / embed_sync(...) for scripts that aren't async.

Cache key = sha256(model, messages, tools, extra kwargs). A cached response is returned without
touching the network, so re-running a stage after a crash is free.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from typing import Any

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    NotFoundError,
    AsyncOpenAI,
    BadRequestError,
    RateLimitError,
)
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from common.config import LLM_CACHE_DIR, settings

log = logging.getLogger(__name__)

_clients: dict[tuple[int, str], AsyncOpenAI] = {}
OPENROUTER = "openrouter:"  # LLM_POOL entries with this prefix go to OpenRouter (a separate rate limit)
_semaphores: dict[tuple[int, str], asyncio.Semaphore] = {}
_pacers: dict[tuple[int, str], list] = {}  # (loop id, model) -> [lock, time of the next free request slot]
_inflight: dict[str, int] = {}  # model -> requests currently waiting or running (load balancing)
_latency: dict[str, float] = {}  # model -> EWMA seconds per successful request (load balancing)
LATENCY_PRIOR_S = 10.0


def client(provider: str = "nvidia") -> AsyncOpenAI:
    # One client per event loop and provider: its connection pool is tied to the loop that created it.
    key = (id(asyncio.get_running_loop()), provider)
    if key not in _clients:
        base_url, api_key = {
            "nvidia": (settings.nvidia_base_url, settings.nvidia_api_key),
            "openrouter": (settings.openrouter_base_url, settings.openrouter_api_key),
        }[provider]
        _clients[key] = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=settings.llm_timeout_s,  # a hung model holds a slot this long; chat() then rotates
            max_retries=0,  # chat() / tenacity own retries
        )
    return _clients[key]


def _semaphore(model: str) -> asyncio.Semaphore:
    # Limits are per model: NVIDIA's free tier throttles each model separately, not the key (2026-10-21:
    # 64 concurrent requests over 8 models drew no key-wide 429). One semaphore per (event loop, model);
    # a semaphore created on one loop can't be awaited on another.
    k = (id(asyncio.get_running_loop()), model)
    if k not in _semaphores:
        _semaphores[k] = asyncio.Semaphore(settings.llm_concurrency)
    return _semaphores[k]


_interval: dict[str, float] = {}  # model -> current seconds between requests (adapts, see _on_ok / _on_429)


def _gap(model: str) -> float:
    return _interval.get(model, 60 / settings.llm_rpm)


async def _pace(model: str) -> None:
    """Space every request attempt to a model (retries included) at least _gap(model) seconds apart. A 429
    returns instantly, so without this the retries alone hammer the API and keep the model throttled."""
    k = (id(asyncio.get_running_loop()), model)
    lock, _ = _pacers.setdefault(k, [asyncio.Lock(), 0.0])
    async with lock:
        slot = _pacers[k][1]
        if (wait := slot - time.monotonic()) > 0:
            await asyncio.sleep(wait)
        _pacers[k][1] = time.monotonic() + _gap(model)


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError)):
        return True
    return isinstance(exc, APIStatusError) and exc.status_code >= 500


# Per-model caps: NVIDIA's free tier caps each model separately, at unpublished and changing rates
# (2026-10-21: ultra/super-vl drew 429s below 35 RPM; deepseek/glm-flash stayed capped for an hour). So every
# model gets its own adaptive rate (AIMD): each success shortens its request gap a little, each 429 lengthens
# it by half. A 429 also benches the model at once for CAP_BENCH_S, doubling on consecutive 429s up to
# CAP_BENCH_MAX_S, and chat() switches to whichever model will be free soonest.
CAP_STRIKES = 1  # consecutive 429s before benching
CAP_BENCH_S = settings.llm_bench_s
CAP_BENCH_MAX_S = 300.0
CAP_ROUNDS = 24  # 429s tolerated per chat() call across all models before raising
MIN_GAP_S, MAX_GAP_S = 60 / (2 * settings.llm_rpm), 30.0
_strikes: dict[str, int] = {}
_benched: dict[str, float] = {}  # model -> monotonic time it may be tried again


def _models(primary: str) -> list[str]:
    """Primary first, then fallbacks; benched models are skipped unless every model is benched."""
    order = list(dict.fromkeys([primary, *settings.llm_fallback_models]))
    now = time.monotonic()
    live = [m for m in order if _benched.get(m, 0) <= now]
    return live or sorted(order, key=lambda m: _benched.get(m, 0))


def _expected_wait(model: str, now: float) -> float:
    """Seconds until this model could start one more request: its pacer slot plus the queue already waiting."""
    try:
        slot = _pacers.get((id(asyncio.get_running_loop()), model), [None, 0.0])[1]
    except RuntimeError:  # no running loop (tests): nothing queued
        slot = 0.0
    lat = _latency.get(model, LATENCY_PRIOR_S)
    queued = _inflight.get(model, 0)
    # Pacing delay, plus the time to work through what's already queued: by request spacing or by observed
    # latency spread over the model's concurrent slots, whichever is slower. Fast models win the next call.
    return max(0.0, slot - now) + max(queued * _gap(model), (queued + 1) * lat / settings.llm_concurrency)


def _pick(primary: str) -> str:
    """With LLM_POOL set: the unbenched pool model that will be free soonest (pool order breaks ties), so calls
    spread over every working model. Without a pool, or with every pool model benched: the fallback chain."""
    now = time.monotonic()
    live = [m for m in settings.llm_pool if _benched.get(m, 0) <= now]
    if live:
        return min(live, key=lambda m: (_expected_wait(m, now), live.index(m)))
    return _models(primary)[0]


def _on_ok(model: str) -> None:
    _strikes[model] = 0
    _interval[model] = max(MIN_GAP_S, _gap(model) * 0.97)


def _on_429(model: str, why: str = "429") -> float:
    """Slow the model down and bench it; returns the bench length in seconds. Also used for timeouts and
    5xx (e.g. 503 ResourceExhausted): retrying the same overloaded model wastes a slot, so rotate instead."""
    _strikes[model] = _strikes.get(model, 0) + 1
    _interval[model] = min(MAX_GAP_S, _gap(model) * 1.5)
    if _strikes[model] < CAP_STRIKES:
        return 0.0
    bench = min(CAP_BENCH_MAX_S, CAP_BENCH_S * 2 ** (_strikes[model] - CAP_STRIKES))
    _benched[model] = time.monotonic() + bench
    log.info("model %s %s #%d: benched %.0fs, gap now %.1fs", model, why, _strikes[model], bench, _gap(model))
    return bench


_retry = retry(
    retry=retry_if_exception(_retryable),
    wait=wait_exponential_jitter(initial=5, max=60),
    stop=stop_after_attempt(8),
    reraise=True,
    before_sleep=lambda rs: log.warning("LLM retry %d after %r", rs.attempt_number, rs.outcome.exception()),
)


def cache_key(kind: str, payload: dict) -> str:
    blob = json.dumps({"kind": kind, **payload}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _cache_path(key: str):
    return LLM_CACHE_DIR / key[:2] / f"{key}.json"


def _cache_get(key: str) -> Any | None:
    p = _cache_path(key)
    if p.exists():
        return json.loads(p.read_text())
    return None


def _cache_put(key: str, value: Any) -> None:
    p = _cache_path(key)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(p)  # atomic, so concurrent writers never leave a half-written file


async def _create_chat(**kwargs):
    """One attempt on one model (no retries here: chat() rotates or retries). Updates the latency EWMA."""
    model = kwargs["model"]
    _inflight[model] = _inflight.get(model, 0) + 1
    try:
        await _pace(model)
        async with _semaphore(model):
            t0 = time.monotonic()
            if model.startswith(OPENROUTER):
                # OpenRouter reserves credit for max_tokens up front; unset, that is the whole context window
                kwargs = {"max_tokens": 4096, **kwargs, "model": model.removeprefix(OPENROUTER)}
                kwargs["extra_body"] = {  # chat_template_kwargs is NVIDIA-only
                    k: v for k, v in kwargs.get("extra_body", {}).items() if k != "chat_template_kwargs"
                }
                resp = await client("openrouter").chat.completions.create(**kwargs)
            else:
                resp = await client().chat.completions.create(**kwargs)
            _latency[model] = 0.8 * _latency.get(model, LATENCY_PRIOR_S) + 0.2 * (time.monotonic() - t0)
            return resp
    finally:
        _inflight[model] -= 1


def _transient(e: BaseException) -> str | None:
    """Short label for errors worth switching models over; None for anything else."""
    if isinstance(e, RateLimitError):
        return "429"
    if isinstance(e, APITimeoutError):
        return "timeout"
    if isinstance(e, APIConnectionError):
        return "connection"
    if isinstance(e, APIStatusError) and e.status_code >= 500:
        return str(e.status_code)
    return None


@_retry
async def _create_embedding(**kwargs):
    await _pace(kwargs["model"])
    async with _semaphore(kwargs["model"]):
        return await client().embeddings.create(**kwargs)


async def chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    model: str | None = None,
    use_cache: bool = True,
    **kwargs,
) -> dict:
    """One chat completion. Returns the assistant message as a plain dict:
    {"role": "assistant", "content": str|None, "tool_calls": [{"id","type","function":{"name","arguments"}}],
     "model": <model that answered>}
    With no `model`, calls are spread over LLM_POOL (the model free soonest first), and a 429 benches that
    model and switches (see CAP_STRIKES); LLM_FALLBACK_MODELS is used only when the whole pool is benched.
    An explicit `model` is never rotated. The cache key uses the requested model.
    """
    pinned = model is not None
    model = model or settings.nvidia_model
    if not model:
        raise RuntimeError("NVIDIA_MODEL is not set in .env")
    kwargs.setdefault("temperature", 0)
    payload = {"model": model, "messages": messages, "tools": tools, **kwargs}
    key = cache_key("chat", payload)
    if use_cache and (hit := _cache_get(key)) is not None:
        # an unpinned hit answered by a model since dropped from the pool is stale: ask again
        if pinned or hit.get("model") in (None, *settings.llm_pool, *settings.llm_fallback_models, model):
            return hit

    req = {"model": model, "messages": messages, **kwargs}
    if not settings.llm_thinking:  # reasoning models (DeepSeek) otherwise spend most tokens thinking
        req["extra_body"] = {"chat_template_kwargs": {"thinking": False}, **req.get("extra_body", {})}
    if tools:
        req["tools"] = tools
    for round_ in range(CAP_ROUNDS):
        m = model if pinned else _pick(model)
        if not pinned and (wait := _benched.get(m, 0) - time.monotonic()) > 0:
            await asyncio.sleep(min(wait, 30))  # every model benched: wait for the soonest one
        try:
            resp = await _create_chat(**{**req, "model": m})
            if not resp.choices:  # OpenRouter occasionally returns choices=None on an upstream error
                raise APIStatusError("empty choices", response=httpx.Response(
                    502, request=httpx.Request("POST", "https://empty-choices")), body=None)
            _on_ok(m)
            break
        except NotFoundError:  # model withdrawn for this account (seen mid-run 2026-10-21): bench it for long
            if pinned or round_ == CAP_ROUNDS - 1:
                raise
            _benched[m] = time.monotonic() + 3600
        except BadRequestError as e:  # a model that can't take this request shape (seen 2026-10-21: llama-3.2
            # rejects a history with several tool_calls in one message): bench it for long and switch
            if pinned or round_ == CAP_ROUNDS - 1 or "tool" not in str(e).lower():
                raise
            log.info("model %s rejected the request (400 %s): benched 3600s", m, str(e)[:120])
            _benched[m] = time.monotonic() + 3600
        except (APIStatusError, APITimeoutError, APIConnectionError) as e:
            why = _transient(e)
            if why is None or round_ == CAP_ROUNDS - 1:
                raise
            if why == "timeout":  # count the timeout as an observed latency, so routing avoids the model
                _latency[m] = 0.8 * _latency.get(m, LATENCY_PRIOR_S) + 0.2 * settings.llm_timeout_s
            bench = _on_429(m, why)
            if pinned:
                await asyncio.sleep(min(bench or CAP_BENCH_S, 60))
    msg = resp.choices[0].message
    out = {
        "role": "assistant",
        "content": msg.content,
        "tool_calls": [tc.model_dump() for tc in (msg.tool_calls or [])],
        "model": m,
    }
    if use_cache:
        _cache_put(key, out)
    return out


async def embed(
    texts: list[str],
    input_type: str = "passage",
    model: str | None = None,
    use_cache: bool = True,
) -> list[list[float]]:
    """Embed texts. NVIDIA retrieval models are asymmetric: use input_type="passage" for stored
    documents and "query" for the lookup text."""
    model = model or settings.nvidia_embed_model
    if not model:
        raise RuntimeError("NVIDIA_EMBED_MODEL is not set in .env")
    dim = settings.nvidia_embed_dim
    payload = {"model": model, "input": texts, "input_type": input_type, "dim": dim}
    key = cache_key("embed", payload)
    if use_cache and (hit := _cache_get(key)) is not None:
        return hit

    resp = await _create_embedding(
        model=model,
        input=texts,
        encoding_format="float",
        dimensions=dim,  # Matryoshka truncation; keeps vector(D) under pgvector's 2000-dim index limit
        extra_body={"input_type": input_type, "truncate": "END"},
    )
    out = [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
    if use_cache:
        _cache_put(key, out)
    return out


def chat_sync(*args, **kwargs) -> dict:
    return asyncio.run(chat(*args, **kwargs))


def embed_sync(*args, **kwargs) -> list[list[float]]:
    return asyncio.run(embed(*args, **kwargs))
