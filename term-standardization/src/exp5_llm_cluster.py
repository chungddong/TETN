"""
실험 5: 파이프라인 간소화 — 2-3단계 LLM 통합 처리
Baseline: variant 탐지(2단계) + 의미 클러스터링(3단계) + LLM 사전화(4단계) = 3단계
실험 5:  LLM이 직접 n-gram 후보를 받아 variant 그룹핑 + 사전 생성 = 1단계

[비교 지표]
- 품질: canonical 적절성, variants 완성도, definition 품질 (샘플 수동 평가)
- 비용: 토큰 수, API 비용
- 속도: 처리 시간

[설계 원칙]
- 공정한 비교를 위해 동일한 C-value 상위 N개 후보를 입력으로 사용
- baseline과 동일한 샘플 범위 (cvalue 상위 100개 multi-gram)
- LLM에게 "이 중 같은 용어의 다른 표기를 묶고 사전 엔트리를 만들어라" 위임
"""

import json
import time
import os
from pathlib import Path
import jsonlines
import yaml
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv(Path(__file__).parent.parent / ".env")


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


SYSTEM_PROMPT = """당신은 농림축산 전문용어 사전 편찬 전문가입니다.
주어진 용어 후보 목록에서 같은 개념의 다른 표기를 묶고, 각 그룹에 대한 사전 엔트리를 생성합니다.

규칙:
1. 같은 개념의 표기 변이(띄어쓰기 차이, 파생어 등)는 하나의 그룹으로 묶음
2. 의미적으로 다른 용어는 별개 그룹으로 분리
3. 각 그룹에서 canonical(가장 표준적인 대표형) 선정
4. 농림축산 전문용어가 아닌 것은 is_domain_term: false로 표시

반드시 아래 JSON 배열 형식으로만 출력:
[
  {
    "canonical": "대표형",
    "variants": ["변형1", "변형2"],
    "definition": "정의",
    "is_domain_term": true,
    "confidence": 0.95
  }
]"""

BATCH_PROMPT = """다음은 농림축산 문서에서 추출된 용어 후보 목록입니다 (C-value 순):

{terms}

위 용어들을 분석하여:
1. 같은 개념의 표기 변이끼리 그룹핑
2. 각 그룹의 사전 엔트리 생성

JSON 배열로만 응답하세요."""


def run_experiment5(
    config_path: str = "config.yaml",
    sample_size: int = 100,
    batch_size: int = 20,
):
    cfg = load_config(config_path)
    out_dir = Path(cfg["data"]["output_dir"])

    api_key = os.environ.get("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key)

    # ── 입력 준비: C-value 상위 multi-gram 후보 ───────────────────
    with jsonlines.open(out_dir / "candidate_terms.jsonl") as r:
        candidates = list(r)

    multi = [c for c in candidates if c["length"] >= 2]
    top_candidates = sorted(multi, key=lambda x: x["cvalue"], reverse=True)[:sample_size]

    print(f"실험 5: LLM 직접 클러스터링+사전화")
    print(f"입력: C-value 상위 {len(top_candidates)}개 multi-gram 후보")
    print(f"배치 크기: {batch_size}개 / 배치")
    print()

    # ── baseline 결과 로드 (비교용) ───────────────────────────────
    baseline_entries = {}
    try:
        with jsonlines.open(out_dir / "draft_glossary.jsonl") as r:
            for e in r:
                baseline_entries[e["source_canonical"]] = e
    except FileNotFoundError:
        pass

    # ── 배치 처리 ─────────────────────────────────────────────────
    results = []
    cost = {"in": 0, "out": 0, "calls": 0}
    parse_errors = 0
    start_time = time.time()

    batches = [top_candidates[i:i+batch_size] for i in range(0, len(top_candidates), batch_size)]

    for batch in tqdm(batches, desc="LLM 클러스터링", unit="배치", dynamic_ncols=True):
        # 용어 목록 구성 (surface + cvalue + freq)
        terms_str = "\n".join(
            f"- {c['surface_spaced']} (C-value={c['cvalue']:.1f}, 빈도={c['freq']})"
            for c in batch
        )
        prompt = BATCH_PROMPT.format(terms=terms_str)

        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                max_tokens=2048,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            cost["in"]  += resp.usage.prompt_tokens
            cost["out"] += resp.usage.completion_tokens
            cost["calls"] += 1

            raw = json.loads(resp.choices[0].message.content)
            # JSON object로 감싸진 경우 처리
            if isinstance(raw, dict):
                entries = raw.get("entries", raw.get("terms", list(raw.values())[0] if raw else []))
            else:
                entries = raw

            for e in entries:
                e["batch_terms"] = [c["surface"] for c in batch]
                results.append(e)

        except Exception as ex:
            parse_errors += 1
            print(f"\n  오류: {ex}")

    elapsed = time.time() - start_time

    # ── 결과 저장 ─────────────────────────────────────────────────
    out_path = out_dir / "exp5_llm_clusters.jsonl"
    with jsonlines.open(out_path, mode="w") as w:
        for r in results:
            w.write(r)

    # ── 비용 계산 ─────────────────────────────────────────────────
    cost_usd = cost["in"] / 1e6 * 0.15 + cost["out"] / 1e6 * 0.60

    print(f"\n{'='*55}")
    print(f"완료: {len(results):,}개 엔트리 → {out_path}")
    print(f"파싱 오류: {parse_errors}개")
    print(f"소요 시간: {elapsed:.1f}s")
    print(f"\n[비용]")
    print(f"  호출: {cost['calls']}회  (in={cost['in']:,} / out={cost['out']:,} tok)")
    print(f"  비용: ${cost_usd:.4f}")
    print()

    # ── 품질 비교 ─────────────────────────────────────────────────
    print("=== 실험 5 결과 샘플 (상위 20개) ===")
    for e in results[:20]:
        print(f"  {e.get('canonical','?'):<20} variants={len(e.get('variants',[]))}개  "
              f"domain={e.get('is_domain_term','?')}  conf={e.get('confidence','?')}")
        print(f"    정의: {str(e.get('definition',''))[:60]}")

    print()
    print("=== baseline vs 실험 5 비교 ===")
    print(f"{'항목':<25} {'Baseline':>12} {'실험 5':>12}")
    print("-" * 52)
    # baseline 동일 범위 비교
    baseline_sample = [e for e in baseline_entries.values()
                       if e.get("source_canonical") in [c["surface"] for c in top_candidates]]
    print(f"{'생성 엔트리 수':<25} {len(baseline_sample):>12} {len(results):>12}")

    # 단계 수
    print(f"{'처리 단계 수':<25} {'3단계(2+3+4)':>12} {'1단계(LLM)':>12}")

    # 비용 (baseline은 전체에서 비율로 추정)
    baseline_cost_sample = 0.1621 * (sample_size / 1070)
    print(f"{'비용 (추정)':<25} ${baseline_cost_sample:>10.4f} ${cost_usd:>10.4f}")
    print(f"{'처리 시간':<25} {'~수분':>12} {f'{elapsed:.0f}s':>12}")

    # 품질 지표
    exp5_domain = sum(1 for e in results if e.get("is_domain_term"))
    baseline_domain = sum(1 for e in baseline_sample if e.get("is_domain_term"))
    print(f"{'도메인 용어 비율':<25} {baseline_domain/max(len(baseline_sample),1)*100:>10.1f}% "
          f"{exp5_domain/max(len(results),1)*100:>10.1f}%")

    avg_variants_baseline = sum(len(e.get("variants",[])) for e in baseline_sample) / max(len(baseline_sample),1)
    avg_variants_exp5 = sum(len(e.get("variants",[])) for e in results) / max(len(results),1)
    print(f"{'평균 variants 수':<25} {avg_variants_baseline:>12.1f} {avg_variants_exp5:>12.1f}")

    # 비용 저장
    with open(out_dir / "exp5_cost.json", "w", encoding="utf-8") as f:
        json.dump({
            "sample_size": sample_size,
            "entries": len(results),
            "calls": cost["calls"],
            "input_tokens": cost["in"],
            "output_tokens": cost["out"],
            "cost_usd": cost_usd,
            "elapsed_sec": elapsed,
            "baseline_cost_usd": baseline_cost_sample,
            "baseline_entries": len(baseline_sample),
        }, f, ensure_ascii=False, indent=2)

    print(f"\n비용 기록 → {out_dir / 'exp5_cost.json'}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=100, help="비교할 후보 수 (default: 100)")
    parser.add_argument("--batch",  type=int, default=20,  help="배치 크기 (default: 20)")
    args = parser.parse_args()
    run_experiment5(sample_size=args.sample, batch_size=args.batch)
