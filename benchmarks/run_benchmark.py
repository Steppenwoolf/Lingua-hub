from __future__ import annotations

import argparse
import asyncio
import json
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
from benchmarks.scoring import score_passage_deterministic, score_word_deterministic

BENCH_DIR = Path(__file__).resolve().parent
DATASET_PATH = BENCH_DIR / "dataset_de_uk_v1.json"
RESULTS_DIR = BENCH_DIR / "results"


def _safe_name(profile: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in profile)


def _parse_profile(spec: str) -> tuple[str, str]:
    """Parse 'model_id@mode' -> (model_id, mode) where mode is default|no_think|think."""
    if "@" in spec:
        model_id, mode = spec.rsplit("@", 1)
        return model_id.strip(), mode.strip().lower()
    return spec.strip(), "default"


async def _lms_list_loaded(base_url: str) -> list[str]:
    async with httpx.AsyncClient(timeout=10.0) as client:
        for path in ("/api/v0/models", "/v1/models"):
            try:
                r = await client.get(f"{base_url.rstrip('/')}{path}")
                if r.status_code == 200:
                    data = r.json().get("data", [])
                    loaded = [m["id"] for m in data if m.get("state", "loaded") == "loaded"]
                    return loaded
            except Exception:
                continue
    return []


async def _lms_chat(
    base_url: str,
    model_id: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
    reasoning_mode: str,
    seed: int = 42,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
    }
    if reasoning_mode == "no_think":
        payload["reasoning_effort"] = "none"
    elif reasoning_mode == "think":
        pass  # Use model's native default reasoning without non-standard "on" (avoids 400 on Mistral/LFM)
    elif reasoning_mode == "official":
        payload["temperature"] = 0.7
        payload["top_p"] = 0.6
        payload["top_k"] = 20
        payload["repetition_penalty"] = 1.05

    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=240.0, write=30.0, pool=10.0)) as client:
        resp = await client.post(f"{base_url.rstrip('/')}/v1/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
    wall_s = time.perf_counter() - t0
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = data.get("usage") or {}
    out_toks = int(usage.get("completion_tokens") or 0)
    tps = (out_toks / wall_s) if wall_s > 0 and out_toks > 0 else 0.0
    return {
        "content": content,
        "reasoning_chars": len(reasoning),
        "tokens_in": int(usage.get("prompt_tokens") or 0),
        "tokens_out": out_toks,
        "wall_time_s": round(wall_s, 3),
        "tps": round(tps, 1),
    }


def _build_passage_messages(text: str, glossary: list[dict[str, str]], *, official: bool = False) -> list[dict[str, str]]:
    if official:
        gloss_block = "\n".join(f"{g['source']} translates to {g['target']}" for g in glossary)
        return [
            {
                "role": "user",
                "content": (
                    "Reference the following translations:\n"
                    f"{gloss_block}\n\n"
                    "[Source Text]\n"
                    f"{text}\n\n"
                    "[Translation Tasks]\n"
                    "1. Preserve paragraph breaks exactly as in the source text.\n"
                    "2. Preserve Konjunktiv I distancing (reported speech must NOT sound like confirmed fact).\n"
                    "3. Translate evidential \"soll ... angeboten haben\" appropriately (e.g. \"нібито запропонував\").\n"
                    "4. Clean PDF line-break hyphens (e.g. Vertrags-verschiebung).\n"
                    "5. Translate the [Source Text] into Ukrainian. Note that you must ONLY output the translated result without any additional explanation."
                ),
            }
        ]
    glossary_lines = "\n".join(f"- {g['source']} => {g['target']}" for g in glossary)
    return [
        {
            "role": "system",
            "content": (
                "You are an expert German-to-Ukrainian journalistic translator (FAZ quality).\n"
                "Rules:\n"
                "- Preserve paragraph breaks verbatim.\n"
                "- Preserve Konjunktiv I distancing (reported speech must NOT sound like confirmed fact).\n"
                "- Translate evidential 'soll ... angeboten haben' properly.\n"
                "- Clean PDF line-break hyphens (e.g. Vertrags-verschiebung).\n"
                "- Follow this mandatory glossary:\n"
                f"{glossary_lines}\n"
                "- Output ONLY the Ukrainian translation."
            ),
        },
        {"role": "user", "content": text},
    ]


def rebuild_leaderboard(results_dir: Path) -> Path:
    files = sorted(results_dir.glob("*.json"))
    rows: list[dict[str, Any]] = []
    for fp in files:
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "summary" not in d:
            continue
        s = d["summary"]
        rows.append(
            {
                "profile": d.get("profile", fp.stem),
                "timestamp": d.get("timestamp", ""),
                "word_det": s["word_det_avg_40"],
                "raw_json": s["raw_json_rate_pct"],
                "rep_json": s["repaired_json_rate_pct"],
                "article": s["article_rate_pct"],
                "purity": s["purity_rate_pct"],
                "word_s": s["word_avg_time_s"],
                "passage_det": s["passage_det_20"],
                "glossary": f"{s['passage_glossary_hits']}/{s['passage_glossary_total']}",
                "passage_s": s["passage_time_s"],
                "tps": s["avg_tps"],
            }
        )

    rows.sort(key=lambda r: (r["word_det"] + r["passage_det"], -r["word_s"]), reverse=True)
    lines = [
        "# Lingua-Hub DE→UK Benchmark Leaderboard (`de_uk_v1`)",
        "",
        "| Model Profile | Word Det /40 | Raw JSON % | Repaired JSON % | Article % | Purity % | Avg Word (s) | Passage Det /20 | Glossary | Passage (s) | Avg TPS | Run Time |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['profile']}` | **{r['word_det']:.1f}** | {r['raw_json']:.0f}% | {r['rep_json']:.0f}% | "
            f"{r['article']:.0f}% | {r['purity']:.0f}% | {r['word_s']:.2f}s | **{r['passage_det']}** | "
            f"{r['glossary']} | {r['passage_s']:.2f}s | {r['tps']:.1f} | {r['timestamp'][:16]} |"
        )
    out = results_dir / "leaderboard.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


async def run_profile(
    profile: str,
    base_url: str,
    dataset: dict[str, Any],
    *,
    skip_warmup: bool = False,
) -> Path:
    model_id, mode = _parse_profile(profile)
    print(f"\n=== Benchmarking profile: {profile} (model={model_id}, mode={mode}) ===")

    if not skip_warmup:
        print("  [warmup] sending 1 discarded warmup request...")
        await _lms_chat(
            base_url,
            model_id,
            [{"role": "user", "content": "Translate DE→UK: Recht"}],
            temperature=0.0,
            max_tokens=32,
            reasoning_mode=mode,
        )

    word_results: list[dict[str, Any]] = []
    word_max_tokens = 1536 if mode == "think" else 512
    for idx, item in enumerate(dataset["words"], 1):
        req = TranslateRequest(
            text=item["term"],
            source_lang="de",
            target_lang="uk",
            context=item.get("context"),
            include_morphology=True,
        )
        msgs = [{"role": m.role, "content": m.content} for m in build_translate_messages(req)]
        if mode == "official":
            merged = "\n\n".join(m["content"] for m in msgs)
            msgs = [{"role": "user", "content": merged}]
        resp = await _lms_chat(
            base_url,
            model_id,
            msgs,
            temperature=0.0,
            max_tokens=word_max_tokens,
            reasoning_mode=mode,
        )
        scored = score_word_deterministic(resp["content"], item["expected"])
        print(
            f"  [{idx:02d}/{len(dataset['words'])}] {item['tier']} {item['term']:<28} "
            f"det={scored['det_score_40']:2d}/40 raw_json={scored['raw_json_ok']} "
            f"art={scored['article_ok']} {resp['wall_time_s']:.2f}s"
        )
        word_results.append({**item, "response": resp, "score": scored})

    passage = dataset["passage"]
    p_msgs = _build_passage_messages(passage["text"], passage["glossary"], official=(mode == "official"))
    p_max_tokens = 6144 if mode == "think" else (4096 if mode == "official" else 1536)
    print("  [passage] translating FAZ 18.12.2026 excerpt...")
    p_resp = await _lms_chat(
        base_url,
        model_id,
        p_msgs,
        temperature=0.2,
        max_tokens=p_max_tokens,
        reasoning_mode=mode,
    )
    p_clean = strip_thought_blocks(p_resp["content"])
    p_score = score_passage_deterministic(p_clean, passage["glossary"])
    print(
        f"  [passage] det={p_score['det_score_20']}/20 "
        f"glossary={p_score['glossary_hits']}/{p_score['glossary_total']} "
        f"paras={p_score['paragraph_count']} {p_resp['wall_time_s']:.2f}s ({p_resp['tps']} tok/s)"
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
                "model_id": model_id,
                "reasoning_mode": mode,
                "timestamp": ts,
                "base_url": base_url,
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
    print(f"  Saved: {out_file}")
    print(f"  Leaderboard updated: {lb}")
    return out_file


async def main() -> None:
    parser = argparse.ArgumentParser(description="Lingua-Hub DE->UK Model Benchmark Runner")
    parser.add_argument("--base-url", default="http://127.0.0.1:8085", help="LM Studio OpenAI-compatible base URL")
    parser.add_argument("--models", nargs="+", required=True, help="Model profiles (e.g. hy-mt3-7b qwen3.8-9b-distill@no_think)")
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--dataset", default=str(DATASET_PATH))
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    for profile in args.models:
        await run_profile(profile, args.base_url, dataset, skip_warmup=args.skip_warmup)


if __name__ == "__main__":
    asyncio.run(main())
