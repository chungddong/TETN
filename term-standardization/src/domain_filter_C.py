"""
방향 C: LLM 프롬프트 개선 — 도메인 특화 판단 강화
기존 generate.py의 is_domain_term 판단이 너무 관대했음
새 프롬프트: "농림축산에서만 쓰이는가?" 명시적 질문 + 반례 제시

비교:
- 기존 프롬프트: is_domain_term true/false + confidence
- 개선 프롬프트: 3단계 판단 (농림특화 / 공통 / 비관련)
"""

import json
import os
import time
import sys, io
from pathlib import Path
import jsonlines
from dotenv import load_dotenv
from openai import OpenAI

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
load_dotenv(Path(__file__).parent.parent / ".env")

SYSTEM_PROMPT_V2 = """당신은 농림축산 도메인 특화 용어를 판별하는 전문가입니다.

판별 기준:
1. **농림특화(agri)**: 농업, 임업, 축산업에서만 또는 주로 쓰이는 전문용어
   예: 구제역백신, 산란계, 인공수정, 가축전염병예방법, 차단방역, 가루쌀
2. **공통(general)**: 농림축산에서도 쓰이지만 다른 분야에서도 흔히 쓰이는 용어
   예: 기술개발, 빅데이터분석, 청년창업, 수출확대, 제품개발, 현장점검
3. **비관련(unrelated)**: 농림축산과 무관하거나 용어 자체가 부적절
   예: 인명, 지명 조합, 문장 조각, 기관명

반드시 JSON으로만 응답:
{
  "domain_type": "agri" | "general" | "unrelated",
  "reason": "한 줄 이유",
  "confidence": 0.0~1.0
}"""

USER_PROMPT_V2 = """용어: {canonical}
variants: {variants}
정의: {definition}

이 용어가 농림축산 특화 용어인지 판별하세요."""


def classify_domain(client, entry: dict, model="gpt-4o-mini") -> dict:
    variants_str = ", ".join(entry.get("variants", [])[:5]) or "(없음)"
    definition   = (entry.get("definition") or "")[:100]

    try:
        resp = client.chat.completions.create(
            model=model,
            max_tokens=150,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_V2},
                {"role": "user",   "content": USER_PROMPT_V2.format(
                    canonical=entry["canonical"],
                    variants=variants_str,
                    definition=definition,
                )},
            ],
        )
        return json.loads(resp.choices[0].message.content), resp.usage.prompt_tokens, resp.usage.completion_tokens
    except Exception as e:
        return {"domain_type": "agri", "reason": f"error: {e}", "confidence": 0.5}, 0, 0


def main():
    # 평가 데이터에서 샘플 50개
    with jsonlines.open("data/output/final_glossary_domain_scored.jsonl") as r:
        all_entries = list(r)

    with open("data/output/phase4_review_results.json", encoding="utf-8") as f:
        user_eval = json.load(f)

    # O/X 균형 샘플
    import random
    random.seed(42)
    o_entries = [e for e in all_entries if user_eval.get(e["canonical"], {}).get("acceptance") == "O"]
    x_entries = [e for e in all_entries if user_eval.get(e["canonical"], {}).get("acceptance") == "X"]
    sample = random.sample(o_entries, min(25, len(o_entries))) + \
             random.sample(x_entries, min(25, len(x_entries)))
    random.shuffle(sample)

    print(f"샘플: {len(sample)}개 (O:{len(o_entries[:25])} X:{len(x_entries[:25])})")
    print()

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    results = []
    cost = {"in": 0, "out": 0}

    from tqdm import tqdm
    for entry in tqdm(sample, desc="LLM 판별", dynamic_ncols=True):
        result, in_tok, out_tok = classify_domain(client, entry)
        cost["in"]  += in_tok
        cost["out"] += out_tok
        results.append({
            "canonical":      entry["canonical"],
            "user_acceptance": user_eval.get(entry["canonical"], {}).get("acceptance", "?"),
            "llm_domain_type": result.get("domain_type", "agri"),
            "llm_reason":     result.get("reason", ""),
            "llm_confidence": result.get("confidence", 0.5),
            "quality_score":  entry.get("quality_score", 0),
        })

    cost_usd = cost["in"] / 1e6 * 0.15 + cost["out"] / 1e6 * 0.6
    print(f"\n비용: ${cost_usd:.4f}")

    # 성능 평가
    correct = sum(1 for r in results
                  if (r["user_acceptance"] == "O" and r["llm_domain_type"] == "agri") or
                     (r["user_acceptance"] == "X" and r["llm_domain_type"] in ("general", "unrelated")))
    total = len(results)
    print(f"\n=== 개선 프롬프트 성능 ===")
    print(f"전체 정확도: {correct}/{total} ({correct/total*100:.1f}%)")

    # domain_type별 분류
    for dt in ("agri", "general", "unrelated"):
        items = [r for r in results if r["llm_domain_type"] == dt]
        o_cnt = sum(1 for r in items if r["user_acceptance"] == "O")
        x_cnt = sum(1 for r in items if r["user_acceptance"] == "X")
        print(f"  {dt:<12}: {len(items)}개  (O:{o_cnt} X:{x_cnt})")

    print(f"\n=== 오분류 케이스 ===")
    print("실제 O인데 general/unrelated로 분류:")
    for r in results:
        if r["user_acceptance"] == "O" and r["llm_domain_type"] != "agri":
            print(f"  {r['canonical']:<25} → {r['llm_domain_type']}  이유: {r['llm_reason'][:50]}")

    print("\n실제 X인데 agri로 분류:")
    for r in results:
        if r["user_acceptance"] == "X" and r["llm_domain_type"] == "agri":
            print(f"  {r['canonical']:<25} → agri  이유: {r['llm_reason'][:50]}")

    # 저장
    out_path = "data/output/domain_filter_C_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n저장: {out_path}")


if __name__ == "__main__":
    main()
