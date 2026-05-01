"""
4단계: LLM 기반 사전 레코드 생성 (OpenAI)
- semantic_groups.jsonl을 입력으로 각 클러스터에서 사전 엔트리 생성
- 출력 스키마: canonical, variants, definition, confidence, is_domain_term
- Cascade 전략: gpt-4o-mini 1차 → confidence < threshold 시 gpt-4o 재처리
- Rate limiting, retry, 비용 로깅 포함
"""

import json
import time
import os
from pathlib import Path
import jsonlines
import yaml
from tqdm import tqdm
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIError

load_dotenv(Path(__file__).parent.parent / ".env")


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── 프롬프트 ─────────────────────────────────────────────────────

SYSTEM_PROMPT = """당신은 농림축산 도메인의 전문 용어 사전 편찬 전문가입니다.
주어진 용어 클러스터를 분석하여 표준 사전 엔트리를 JSON으로 생성합니다.

규칙:
1. canonical: 가장 표준적이고 완전한 형태의 대표 용어 (붙여쓰기 표준형)
2. variants: 동일 개념의 다른 표기 목록 (파생어·접두어 붙은 것은 제외)
3. definition: 농림축산 맥락에서의 간결한 설명 (1~2문장)
4. is_domain_term: 농림축산 전문 용어 여부 (true/false)
5. confidence: 0.0~1.0 확신도
   - 0.9+: 명확한 전문용어
   - 0.7~0.9: 전문용어이나 표기 불확실
   - 0.5~0.7: 일반어와 혼용 가능
   - 0.5 미만: 전문용어로 보기 어려움

반드시 JSON만 출력하세요. 설명 없이 JSON만."""

CLUSTER_PROMPT = """다음은 농림축산 문서에서 추출된 용어 클러스터입니다.

멤버 용어 목록 (C-value 점수 순):
{members}

전체 variant 표기 (참고용):
{variants}

출현 빈도: {freq}회, C-value: {cvalue}

아래 JSON 형식으로 사전 엔트리를 생성하세요:
{{
  "canonical": "표준형",
  "variants": ["변형1", "변형2"],
  "definition": "정의",
  "is_domain_term": true,
  "confidence": 0.95
}}"""

UNIGRAM_PROMPT = """다음은 농림축산 문서에서 빈번히 등장한 단어입니다.

단어: {canonical}
출현 빈도: {freq}회, C-value: {cvalue}

이 단어가 농림축산 전문 용어인지 판단하고 아래 JSON으로 응답하세요:
{{
  "canonical": "{canonical}",
  "variants": [],
  "definition": "정의 (전문용어가 아니면 null)",
  "is_domain_term": true,
  "confidence": 0.9
}}"""


# ── LLM 호출 ─────────────────────────────────────────────────────

def call_llm(
    client: OpenAI,
    model: str,
    prompt: str,
    max_tokens: int = 512,
    max_retries: int = 3,
) -> tuple[dict | None, int, int]:
    """(결과, input_tokens, output_tokens) 반환."""
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
            )
            text = resp.choices[0].message.content.strip()
            result = json.loads(text)
            in_tok  = resp.usage.prompt_tokens
            out_tok = resp.usage.completion_tokens
            return result, in_tok, out_tok

        except json.JSONDecodeError:
            if attempt == max_retries - 1:
                return None, 0, 0
            time.sleep(1)
        except RateLimitError:
            time.sleep(2 ** attempt * 5)
        except APIError:
            if attempt == max_retries - 1:
                raise
            time.sleep(2 ** attempt)

    return None, 0, 0


def build_cluster_prompt(group: dict) -> str:
    members = sorted(group["members"], key=lambda x: x["max_cvalue"], reverse=True)
    members_str = "\n".join(
        f"  - {m['canonical']} (cval={m['max_cvalue']}, freq={m['total_freq']})"
        for m in members[:10]
    )
    variants_str = ", ".join(group["variants"][:20])
    return CLUSTER_PROMPT.format(
        members=members_str,
        variants=variants_str,
        freq=group["total_freq"],
        cvalue=group["max_cvalue"],
    )


def build_unigram_prompt(group: dict) -> str:
    return UNIGRAM_PROMPT.format(
        canonical=group["canonical"],
        freq=group["total_freq"],
        cvalue=group["max_cvalue"],
    )


# ── 메인 ─────────────────────────────────────────────────────────

def generate(
    config_path: str = "config.yaml",
    cascade_threshold: float = 0.7,
    limit: int | None = None,
    skip_unigrams: bool = False,
):
    cfg = load_config(config_path)
    out_dir = Path(cfg["data"]["output_dir"])

    mini_model   = "gpt-4o-mini"
    strong_model = "gpt-4o"

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY 환경변수 또는 .env 파일을 확인하세요.")
    client = OpenAI(api_key=api_key)

    in_path  = out_dir / "semantic_groups.jsonl"
    out_path = out_dir / "draft_glossary.jsonl"

    with jsonlines.open(in_path) as r:
        all_groups = list(r)

    cluster_groups = [g for g in all_groups if g["cluster_id"] >= 0 and not g["is_noise"]]
    noise_groups   = [g for g in all_groups if g["is_noise"]]
    unigram_groups = [g for g in all_groups if g["cluster_id"] == -2]

    print(f"의미 클러스터: {len(cluster_groups):,}개")
    print(f"노이즈(미분류): {len(noise_groups):,}개")
    print(f"1-gram:       {len(unigram_groups):,}개")

    targets = cluster_groups + noise_groups
    if not skip_unigrams:
        targets += unigram_groups
    if limit:
        targets = targets[:limit]
        print(f"[테스트 모드] {limit}개만 처리")

    print(f"\n총 처리 대상: {len(targets):,}개")
    print(f"Cascade: {mini_model} 1차 → confidence < {cascade_threshold} 시 {strong_model} 재처리\n")

    results = []
    cost = {"mini_in": 0, "mini_out": 0, "strong_in": 0, "strong_out": 0,
            "mini_calls": 0, "strong_calls": 0}
    parse_errors = 0

    with jsonlines.open(out_path, mode="w") as writer, \
         tqdm(targets, desc="사전 생성", unit="그룹", dynamic_ncols=True) as pbar:

        for group in pbar:
            is_unigram = group["cluster_id"] == -2
            prompt = build_unigram_prompt(group) if is_unigram else build_cluster_prompt(group)

            # 1차: mini
            result, in_tok, out_tok = call_llm(client, mini_model, prompt)
            cost["mini_in"]    += in_tok
            cost["mini_out"]   += out_tok
            cost["mini_calls"] += 1
            used_model = mini_model

            if result is None:
                parse_errors += 1
                continue

            # Cascade: confidence 낮으면 강력 모델 재처리
            if result.get("confidence", 1.0) < cascade_threshold:
                result2, in_tok2, out_tok2 = call_llm(client, strong_model, prompt, max_tokens=768)
                cost["strong_in"]    += in_tok2
                cost["strong_out"]   += out_tok2
                cost["strong_calls"] += 1
                if result2 is not None:
                    result = result2
                    used_model = strong_model

            entry = {
                "cluster_id":       group["cluster_id"],
                "canonical":        result.get("canonical", group["canonical"]),
                "variants":         result.get("variants", []),
                "definition":       result.get("definition"),
                "is_domain_term":   result.get("is_domain_term", True),
                "confidence":       result.get("confidence", 0.5),
                "used_model":       used_model,
                "source_canonical": group["canonical"],
                "source_freq":      group["total_freq"],
                "source_cvalue":    group["max_cvalue"],
                "in_gold":          group["in_gold"],
                "is_unigram":       is_unigram,
            }
            results.append(entry)
            writer.write(entry)

            pbar.set_postfix(mini=cost["mini_calls"], strong=cost["strong_calls"], err=parse_errors, refresh=False)

    # ── 비용 계산 (2025 기준) ─────────────────────────────────────
    # gpt-4o-mini: input $0.15/MTok, output $0.60/MTok
    # gpt-4o:      input $2.50/MTok, output $10.00/MTok
    mini_cost   = cost["mini_in"]   / 1e6 * 0.15 + cost["mini_out"]   / 1e6 * 0.60
    strong_cost = cost["strong_in"] / 1e6 * 2.50 + cost["strong_out"] / 1e6 * 10.00
    total_cost  = mini_cost + strong_cost

    domain_count = sum(1 for r in results if r.get("is_domain_term"))
    high_conf    = sum(1 for r in results if r.get("confidence", 0) >= 0.9)

    print(f"\n{'='*55}")
    print(f"완료: {len(results):,}개 엔트리 → {out_path}")
    print(f"파싱 오류: {parse_errors}개")
    print(f"\n[LLM 사용량]")
    print(f"  {mini_model:15} 호출: {cost['mini_calls']:,}회  (in={cost['mini_in']:,} / out={cost['mini_out']:,} tok)")
    print(f"  {strong_model:15} 호출: {cost['strong_calls']:,}회  (in={cost['strong_in']:,} / out={cost['strong_out']:,} tok)")
    print(f"\n[비용 추정]")
    print(f"  {mini_model}: ${mini_cost:.4f}")
    print(f"  {strong_model}:      ${strong_cost:.4f}")
    print(f"  합계:          ${total_cost:.4f}")
    print(f"\n[품질 지표]")
    print(f"  도메인 용어 분류: {domain_count:,}개 ({domain_count/max(len(results),1)*100:.1f}%)")
    print(f"  confidence 0.9+: {high_conf:,}개 ({high_conf/max(len(results),1)*100:.1f}%)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit",       type=int,   default=None, help="테스트용 처리 건수 제한")
    parser.add_argument("--threshold",   type=float, default=0.7,  help="Cascade threshold (default: 0.7)")
    parser.add_argument("--no-unigrams", action="store_true",      help="1-gram 처리 건너뛰기")
    args = parser.parse_args()

    generate(
        cascade_threshold=args.threshold,
        limit=args.limit,
        skip_unigrams=args.no_unigrams,
    )
