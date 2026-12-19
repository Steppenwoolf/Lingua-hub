from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.providers.base import TranslateRequest, build_translate_messages, strip_thought_blocks
from benchmarks.run_benchmark import DATASET_PATH, RESULTS_DIR, _build_passage_messages, _safe_name, rebuild_leaderboard
from benchmarks.scoring import score_passage_deterministic, score_word_deterministic


def _load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    env_path = ROOT / ".env"
    if env_path.exists():
        for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _get_key(env_name: str) -> str:
    val = os.getenv(env_name, "").strip() or _load_env().get(env_name, "")
    if not val:
        raise RuntimeError(f"Missing {env_name} in environment or .env")
    return val


async def _call_gemini(
    client: httpx.AsyncClient,
    api_key: str,
    model_id: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    sys_parts = [m["content"] for m in messages if m["role"] == "system"]
    contents = [
        {
            "role": "model" if m["role"] == "assistant" else "user",
            "parts": [{"text": m["content"]}],
        }
        for m in messages
        if m["role"] != "system"
    ]
    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
            "thinkingConfig": {"thinkingLevel": "MINIMAL"},
        },
    }
    if sys_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    for attempt in range(5):
        t0 = time.perf_counter()
        resp = await client.post(url, headers={"x-goog-api-key": api_key}, json=payload)
        wall_s = time.perf_counter() - t0
        if resp.status_code == 400 and "thinkingLevel" in resp.text and "thinkingConfig" in payload["generationConfig"]:
            payload["generationConfig"].pop("thinkingConfig", None)
            continue
        if resp.status_code == 429 and attempt < 4:
            wait_s = 15 * (attempt + 1)
            print(f"    [429 rate limit] backing off {wait_s}s...", flush=True)
            await asyncio.sleep(wait_s)
            continue
        if resp.status_code >= 500 and attempt < 4:
            wait_s = 8 * (attempt + 1)
            print(f"    [{resp.status_code} transient] backing off {wait_s}s...", flush=True)
            await asyncio.sleep(wait_s)
            continue
        resp.raise_for_status()
        data = resp.json()
        cands = data.get("candidates") or [{}]
        parts = ((cands[0].get("content") or {}).get("parts")) or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        reasoning_chars = sum(len(p.get("text", "")) for p in parts if p.get("thought"))
        usage = data.get("usageMetadata") or {}
        out_toks = int(usage.get("candidatesTokenCount") or 0)
        in_toks = int(usage.get("promptTokenCount") or 0)
        return {
            "content": text,
            "reasoning_chars": reasoning_chars,
            "tokens_in": in_toks,
            "tokens_out": out_toks,
            "wall_time_s": round(wall_s, 3),
            "tps": round(out_toks / wall_s, 1) if wall_s > 0 and out_toks > 0 else 0.0,
        }
    raise RuntimeError("Exceeded retry attempts for Gemini API")


async def _call_mistral(
    client: httpx.AsyncClient,
    api_key: str,
    model_id: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    url = "https://api.mistral.ai/v1/chat/completions"
    for attempt in range(4):
        t0 = time.perf_counter()
        resp = await client.post(url, headers={"Authorization": f"Bearer {api_key}"}, json=payload)
        wall_s = time.perf_counter() - t0
        if resp.status_code == 429 and attempt < 3:
            wait_s = 12 * (attempt + 1)
            print(f"    [429 rate limit] backing off {wait_s}s...", flush=True)
            await asyncio.sleep(wait_s)
            continue
        if resp.status_code >= 500 and attempt < 3:
            await asyncio.sleep(5 * (attempt + 1))
            continue
        resp.raise_for_status()
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        raw_content = msg.get("content") or ""
        if isinstance(raw_content, list):
            text = "".join(p.get("text", "") for p in raw_content if isinstance(p, dict) and p.get("type") == "text")
            r_chars = sum(len(str(p.get("thinking", ""))) for p in raw_content if isinstance(p, dict) and p.get("type") == "thinking")
        else:
            text = str(raw_content)
            r_chars = 0
        usage = data.get("usage") or {}
        out_toks = int(usage.get("completion_tokens") or 0)
        in_toks = int(usage.get("prompt_tokens") or 0)
        return {
            "content": text,
            "reasoning_chars": r_chars,
            "tokens_in": in_toks,
            "tokens_out": out_toks,
            "wall_time_s": round(wall_s, 3),
            "tps": round(out_toks / wall_s, 1) if wall_s > 0 and out_toks > 0 else 0.0,
        }
    raise RuntimeError("Exceeded retry attempts for Mistral API")


async def run_cloud_model(provider: str, model_id: str, dataset: dict[str, Any], delay_s: float) -> Path:
    profile = f"{provider}:{model_id}"
    api_key = _get_key("GEMINI_API_KEY" if provider == "gemini" else "MISTRAL_API_KEY")
    caller = _call_gemini if provider == "gemini" else _call_mistral
    print(f"\n=== Cloud Benchmark: {profile} (delay={delay_s}s) ===", flush=True)

    word_results: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=120.0, write=20.0, pool=10.0)) as client:
        for idx, item in enumerate(dataset["words"], 1):
            if idx > 1 and delay_s > 0:
                await asyncio.sleep(delay_s)
            req = TranslateRequest(
                text=item["term"],
                source_lang="de",
                target_lang="uk",
                context=item.get("context"),
                include_morphology=True,
            )
            msgs = [{"role": m.role, "content": m.content} for m in build_translate_messages(req)]
            resp = await caller(client, api_key, model_id, msgs, temperature=0.0, max_tokens=1536)
            scored = score_word_deterministic(resp["content"], item["expected"])
            print(
                f"  [{idx:02d}/{len(dataset['words'])}] {item['tier']} {item['term']:<28} "
                f"det={scored['det_score_40']:2d}/40 raw_json={scored['raw_json_ok']} "
                f"art={scored['article_ok']} {resp['wall_time_s']:.2f}s",
                flush=True,
            )
            word_results.append({**item, "response": resp, "score": scored})

        if delay_s > 0:
            await asyncio.sleep(delay_s)
        passage = dataset["passage"]
        p_msgs = _build_passage_messages(passage["text"], passage["glossary"])
        print("  [passage] translating FAZ 18.12.2026 excerpt...", flush=True)
        p_resp = await caller(client, api_key, model_id, p_msgs, temperature=0.2, max_tokens=3072)

    p_clean = strip_thought_blocks(p_resp["content"])
    p_score = score_passage_deterministic(p_clean, passage["glossary"])
    print(
        f"  [passage] det={p_score['det_score_20']}/20 "
        f"glossary={p_score['glossary_hits']}/{p_score['glossary_total']} "
        f"paras={p_score['paragraph_count']} {p_resp['wall_time_s']:.2f}s ({p_resp['tps']} tok/s)",
        flush=True,
    )

    n = len(word_results)
    summary = {
        "word_count": n,
        "word_det_avg_40": round(sum(w["score"]["det_score_40"] for w in word_results) / n, 2),
        "raw_json_rate_pct": round(100 * sum(1 for w in word_results if w["score"]["raw_json_ok"]) / n, 1),
        "repaired_json_rate_pct": round(100 * sum(1 for w in word_results if w["score"]["repaired_json_ok"]) / n, 1),
        "article_rate_pct": round(100 * sum(1 for w in word_results if w["score"]["article_ok"]) / n, 1),
        "purity_rate_pct": round(100 * sum(1 for w in word_results if w["score"]["target_lang_purity"]) / n, 1),
        "word_avg_time_s": round(sum(w["response"]["wall_time_s"] for w in word_results) / n, 2),
        "passage_det_20": p_score["det_score_20"],
        "passage_glossary_hits": p_score["glossary_hits"],
        "passage_glossary_total": p_score["glossary_total"],
        "passage_time_s": p_resp["wall_time_s"],
        "avg_tps": round(
            (sum(w["response"]["tps"] for w in word_results) + p_resp["tps"]) / (n + 1),
            1,
        ),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    out_file = RESULTS_DIR / f"{ts}_{_safe_name(profile)}.json"
    out_file.write_text(
        json.dumps(
            {
                "dataset_id": dataset["dataset_id"],
                "dataset_version": dataset["version"],
                "profile": profile,
                "provider": provider,
                "model_id": model_id,
                "timestamp": ts,
                "summary": summary,
                "words": word_results,
                "passage": {
                    "id": passage["id"],
                    "source": passage["source"],
                    "response": p_resp,
                    "translated_text": p_clean,
                    "score": p_score,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    lb = rebuild_leaderboard(RESULTS_DIR)
    print(f"  Saved: {out_file}\n  Leaderboard updated: {lb}", flush=True)
    return out_file


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["gemini", "mistral"], required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--delay", type=float, default=3.5)
    args = parser.parse_args()
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    for mid in args.models:
        await run_cloud_model(args.provider, mid, dataset, args.delay)


if __name__ == "__main__":
    asyncio.run(main())
