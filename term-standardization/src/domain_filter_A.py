"""
방향 A: 위키피디아 한국어 덤프로 Weirdness 계산
Ahmad et al. (1999) Weirdness = p_domain(t) / p_general(t)
높을수록 도메인 특화어, 낮을수록 일반어
"""

import math
import collections
import json
import numpy as np
import sys, io
from pathlib import Path
import jsonlines
from tqdm import tqdm

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

WIKI_SAMPLE_SIZE = 30000   # 위키피디아 샘플 문서 수 (속도/정확도 균형)
CACHE_PATH = Path("data/processed/wiki_unigram_freq.json")


def build_wiki_unigram_freq():
    """위키피디아에서 한국어 명사 단어 빈도 구축."""
    from datasets import load_dataset
    from kiwipiepy import Kiwi

    print(f"  위키피디아 한국어 {WIKI_SAMPLE_SIZE:,}개 문서 로드 중...")
    wiki = load_dataset(
        "wikimedia/wikipedia", "20231101.ko",
        split="train", trust_remote_code=True
    )
    sample = wiki.shuffle(seed=42).select(range(WIKI_SAMPLE_SIZE))

    kiwi = Kiwi()
    freq = collections.Counter()
    total_tokens = 0

    for doc in tqdm(sample, desc="  위키 형태소 분석", unit="문서", dynamic_ncols=True, leave=False):
        text = (doc.get("text") or "")[:1000]  # 문서 앞 1000자만
        if not text:
            continue
        for token in kiwi.tokenize(text):
            if token.tag in ("NNG", "NNP", "NNB", "SL"):
                freq[token.form] += 1
                total_tokens += 1

    print(f"  위키 어휘: {len(freq):,}개  토큰: {total_tokens:,}개")
    result = {"freq": dict(freq), "total_tokens": total_tokens}
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    print(f"  캐시 저장: {CACHE_PATH}")
    return result


def load_or_build_wiki():
    if CACHE_PATH.exists():
        print(f"  위키 캐시 로드: {CACHE_PATH}")
        with open(CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return build_wiki_unigram_freq()


def compute_weirdness(surface: str, domain_freq: dict, domain_tokens: int,
                      wiki_freq: dict, wiki_tokens: int) -> float:
    """
    Weirdness(t) = (f_domain(t) / N_domain) / (f_wiki(t) / N_wiki)
    Laplace smoothing 적용.
    """
    V = len(domain_freq) + len(wiki_freq)
    f_d = domain_freq.get(surface, 0) + 1
    f_w = wiki_freq.get(surface, 0) + 1
    p_domain = f_d / (domain_tokens + V)
    p_wiki   = f_w / (wiki_tokens + V)
    if p_wiki == 0:
        return float("inf")
    return p_domain / p_wiki


def main():
    # ── 도메인 코퍼스 유니그램 빈도 ──────────────────────────────
    print("[1/4] 도메인 코퍼스 유니그램 빈도 로드...")
    with jsonlines.open("data/output/candidate_terms.jsonl") as r:
        candidates = list(r)

    # 1-gram 후보에서 unigram 빈도 수집
    domain_freq = {c["surface"]: c["freq"] for c in candidates if c["length"] == 1}
    # multi-gram 구성 unigram도 포함
    from collections import Counter
    domain_uni = Counter()
    for c in candidates:
        if c["length"] == 1:
            domain_uni[c["surface"]] += c["freq"]
        else:
            for tok in c["term"]:
                domain_uni[tok] += c["freq"]

    domain_tokens = sum(domain_uni.values())
    print(f"  도메인 어휘: {len(domain_uni):,}개  토큰: {domain_tokens:,}개")

    # ── 위키피디아 유니그램 빈도 ─────────────────────────────────
    print("[2/4] 위키피디아 유니그램 빈도 구축...")
    wiki = load_or_build_wiki()
    wiki_freq   = wiki["freq"]
    wiki_tokens = wiki["total_tokens"]

    # ── glossary 엔트리별 Weirdness 계산 ─────────────────────────
    print("[3/4] Weirdness 계산...")
    with jsonlines.open("data/output/final_glossary_domain_scored.jsonl") as r:
        glossary = list(r)

    for entry in tqdm(glossary, desc="  Weirdness", unit="항목", dynamic_ncols=True, leave=False):
        src = entry["source_canonical"]
        # canonical의 구성 unigram들의 Weirdness 평균
        tokens = [src] if len(src) <= 4 else list(src)  # 단어 분리 근사
        # 더 정확하게: candidate에서 term 튜플 찾기
        cand = next((c for c in candidates if c["surface"] == src), None)
        if cand and cand["term"]:
            tokens = list(cand["term"])

        weirdness_vals = [
            compute_weirdness(tok, domain_uni, domain_tokens, wiki_freq, wiki_tokens)
            for tok in tokens
        ]
        # geometric mean
        log_sum = sum(math.log(max(w, 1e-10)) for w in weirdness_vals)
        weirdness = math.exp(log_sum / len(weirdness_vals))

        entry["weirdness"] = round(weirdness, 4)
        # weirdness를 domain_specificity에 결합
        entry["domain_metrics"]["weirdness"] = round(weirdness, 4)

        # 업데이트된 최종 점수 (weirdness 추가)
        w_score = math.tanh(math.log(max(weirdness, 0.01)))  # 0~1 정규화
        entry["domain_specificity_v2"] = round(
            0.25 * entry["domain_metrics"]["nde_score"] +
            0.25 * entry["domain_metrics"]["ridf_score"] +
            0.15 * entry["domain_metrics"]["burst_score"] +
            0.15 * entry["domain_metrics"]["kl_score"] +
            0.20 * max(w_score, 0.0),
            4
        )
        entry["final_score_v2"] = round(
            0.6 * entry.get("quality_score", 0.5) +
            0.4 * entry["domain_specificity_v2"], 4
        )

    # ── 결과 저장 ─────────────────────────────────────────────────
    print("[4/4] 결과 저장...")
    out_path = Path("data/output/final_glossary_weirdness.jsonl")
    glossary.sort(key=lambda x: x.get("final_score_v2", 0), reverse=True)
    with jsonlines.open(out_path, mode="w") as w:
        for e in glossary:
            w.write(e)

    # ── 평가 ─────────────────────────────────────────────────────
    with open("data/output/phase4_review_results.json", encoding="utf-8") as f:
        user_eval = json.load(f)

    o_w = [e["weirdness"] for e in glossary if user_eval.get(e["canonical"],{}).get("acceptance")=="O"]
    x_w = [e["weirdness"] for e in glossary if user_eval.get(e["canonical"],{}).get("acceptance")=="X"]

    print(f"\n완료: {len(glossary):,}개 → {out_path}")
    print(f"\n=== Weirdness 분포 ===")
    all_w = [e["weirdness"] for e in glossary]
    print(f"전체: 평균={np.mean(all_w):.3f}  중앙값={np.median(all_w):.3f}")
    if o_w: print(f"O판정: 평균={np.mean(o_w):.3f}  중앙값={np.median(o_w):.3f}")
    if x_w: print(f"X판정: 평균={np.mean(x_w):.3f}  중앙값={np.median(x_w):.3f}")
    if o_w and x_w:
        print(f"O-X 차이: {np.mean(o_w)-np.mean(x_w):+.3f}")

    print(f"\n=== X 판정 용어 Weirdness ===")
    x_terms = ['기술개발','빅데이터분석','청년창업','제품개발','수출확대','맞춤형','융복합']
    for term in x_terms:
        e = next((e for e in glossary if e['canonical'] == term), None)
        if e: print(f"  {term:<20} weirdness={e['weirdness']:.3f}  ds_v2={e['domain_specificity_v2']:.3f}")

    print(f"\n=== O 판정 용어 Weirdness ===")
    o_terms = ['구제역백신','산란계','인공수정','가축전염병','예방적살처분','차단방역']
    for term in o_terms:
        e = next((e for e in glossary if e['canonical'] == term), None)
        if e: print(f"  {term:<20} weirdness={e['weirdness']:.3f}  ds_v2={e['domain_specificity_v2']:.3f}")


if __name__ == "__main__":
    main()
