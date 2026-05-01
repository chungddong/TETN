"""
1단계: 용어 후보 추출
- 한국어 명사구 패턴 기반 n-gram 후보 수집
- C-value 알고리즘으로 다중어 용어 점수화
- 빈도 하한 필터 적용
- 결과를 candidate_terms.jsonl 로 저장

[설계 메모]
gold 용어(metadata.terminology)는 노이즈가 있음:
  - 일반 명사 포함 ('상황', '지방', '장관' 등)
  - 실제 도메인 용어 누락 케이스 존재
따라서 gold를 strict ground truth로 쓰지 않고 soft reference로만 활용.
추출 자체는 C-value 기반으로 독립적으로 수행.
"""

import math
import collections
from pathlib import Path
import jsonlines
import yaml
from tqdm import tqdm

# ── 노이즈 필터 설정 ─────────────────────────────────────────────

# 기관명 접미어 — 이 단어로 끝나는 multi-gram은 기관명으로 간주
ORG_SUFFIXES = {
    "진흥청", "식품부", "과학원", "연구원", "연구소", "협회", "위원회",
    "사무소", "본부", "청", "부", "처", "원", "소", "센터",
}

# 기관명 포함 단어 — term 내 어느 위치에 있어도 기관명 조각으로 간주
ORG_INNER_WORDS = {
    "진흥청", "국립", "식품부", "과학원", "연구원", "연구소",
}

# 접미사 시작 토큰 — 형태소 분리 오류로 앞 단어가 잘린 케이스
# 예: '성 조류' = 병원性의 '성'이 분리되어 시작됨 → 무조건 노이즈
SUFFIX_START_TOKENS = {
    "성", "적", "형", "계", "률", "량", "화", "기",
    "별", "제", "권", "력", "감", "성적",
}

# 인명 블랙리스트 (고빈도 등장 인명 수동 추가)
PERSON_BLACKLIST = {
    "송미령", "박병홍", "송미", "박병", "미령", "병홍",
}

# 일반어 1-gram 블랙리스트 — 도메인 특이도 없는 고빈도 일반 명사
COMMON_WORD_BLACKLIST = {
    "이번", "관련", "지속", "현재", "이후", "경우", "상황", "지방",
    "국내", "국외", "해당", "부분", "내용", "방향", "관계", "중심",
    "추진", "지원", "확대", "강화", "개선", "활용", "운영",
}


# ── 한국어 명사구 패턴 ──────────────────────────────────────────
# Kiwi 품사 태그 기준
# NNG: 일반명사, NNP: 고유명사, NNB: 의존명사
# XPN: 접두사, XSN: 명사파생접미사, SL: 외래어
NOUN_TAGS = {"NNG", "NNP", "NNB", "SL", "XSN"}

# 단독으로 용어가 되기 위한 최소 태그 조건 (단어 수 1인 경우)
SINGLE_NOUN_TAGS = {"NNG", "NNP", "SL"}


def is_noun_token(tag: str) -> bool:
    return tag in NOUN_TAGS


def extract_ngrams_from_morphs(morph_list: list[dict], max_len: int = 6) -> list[tuple]:
    """
    형태소 목록에서 명사구 n-gram을 추출.
    연속된 명사 토큰만 대상으로 하고, 조사/어미로 끊김.
    반환: [(form1, form2, ...), ...]  — 튜플 형태의 용어 후보
    """
    ngrams = []
    n = len(morph_list)

    for i in range(n):
        if not is_noun_token(morph_list[i]["tag"]):
            continue
        # i에서 시작하는 연속 명사 구간 탐색
        for j in range(i + 1, min(i + max_len + 1, n + 1)):
            if j < n and not is_noun_token(morph_list[j]["tag"]):
                break
            span = morph_list[i:j]
            if len(span) == 1 and span[0]["tag"] not in SINGLE_NOUN_TAGS:
                continue
            ngrams.append(tuple(t["form"] for t in span))

    return ngrams


def compute_cvalue(
    freq: dict[tuple, int],
    max_term_len: int = 6,
) -> dict[tuple, float]:
    """
    C-value 알고리즘 (Frantzi et al., 1998)

    C-value(a) =
      log2(|a|) * f(a)                           if a is not nested
      log2(|a|) * (f(a) - (1/|t(a)|) * sum(f(b))) if a is nested in some b

    |a|: 용어 길이(형태소 수)
    f(a): 빈도
    t(a): a를 포함하는 더 긴 후보 용어 집합
    """
    # 각 후보가 포함된 더 긴 후보 목록 수집
    # contained_in[a] = {b: b는 a를 부분 포함하는 더 긴 용어}
    contained_in: dict[tuple, set] = collections.defaultdict(set)

    candidates = sorted(freq.keys(), key=lambda x: len(x), reverse=True)

    for longer in candidates:
        if len(longer) < 2:
            continue
        # longer의 모든 부분 n-gram 확인
        for size in range(1, len(longer)):
            for start in range(len(longer) - size + 1):
                sub = longer[start: start + size]
                if sub in freq:
                    contained_in[sub].add(longer)

    cvalue = {}
    for term, f in freq.items():
        length = len(term)
        if length == 0:
            continue
        log_len = math.log2(max(length, 2))

        nested_terms = contained_in.get(term, set())
        if not nested_terms:
            cvalue[term] = log_len * f
        else:
            sum_freq_nested = sum(freq.get(b, 0) for b in nested_terms)
            adjusted = f - sum_freq_nested / len(nested_terms)
            cvalue[term] = log_len * adjusted

    return cvalue


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    processed_dir = Path(cfg["data"]["processed_dir"])
    out_dir = Path(cfg["data"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    min_freq = cfg["extraction"]["min_freq"]
    max_term_len = cfg["extraction"]["max_term_len"]

    corpus_path = processed_dir / "corpus.jsonl"
    print(f"입력: {corpus_path}")

    # ── 1. 빈도 수집 ─────────────────────────────────────────────
    freq: dict[tuple, int] = collections.Counter()
    doc_freq: dict[tuple, int] = collections.Counter()  # 문서 빈도 (DF)
    total_docs = 0

    print("\n[1/3] n-gram 빈도 수집 중...")
    with jsonlines.open(corpus_path) as reader:
        docs = list(reader)

    total_docs = len(docs)

    for doc in tqdm(docs, desc="빈도 수집", unit="문서", dynamic_ncols=True):
        seen_in_doc = set()
        for morph_sent in doc["morphs"]:
            ngrams = extract_ngrams_from_morphs(morph_sent, max_term_len)
            for ng in ngrams:
                freq[ng] += 1
                if ng not in seen_in_doc:
                    doc_freq[ng] += 1
                    seen_in_doc.add(ng)

    print(f"  추출된 고유 n-gram 수: {len(freq):,}")

    # ── 2. 빈도 하한 필터 ────────────────────────────────────────
    freq = {k: v for k, v in freq.items() if v >= min_freq}
    doc_freq = {k: v for k, v in doc_freq.items() if k in freq}
    print(f"  min_freq={min_freq} 필터 후: {len(freq):,}")

    # ── 3. C-value 계산 ──────────────────────────────────────────
    print("\n[2/3] C-value 계산 중...")
    cval = compute_cvalue(freq, max_term_len)

    # ── 4. gold 용어 집합 (soft reference용) ─────────────────────
    gold_set: set[str] = set()
    for doc in docs:
        for t in doc.get("gold_terms", []):
            gold_set.add(t.strip())

    # ── 5. 결과 저장 ─────────────────────────────────────────────
    print("\n[3/3] 결과 저장 중...")
    out_path = out_dir / "candidate_terms.jsonl"

    results = []
    filtered_count = 0
    for term, cv in cval.items():
        surface = "".join(term)
        surface_spaced = " ".join(term)
        length = len(term)

        # 기관명 필터 1: 마지막 토큰이 기관명 접미어인 경우
        if length >= 2 and term[-1] in ORG_SUFFIXES:
            filtered_count += 1
            continue

        # 기관명 필터 2: 기관명 내부 단어를 포함하는 경우
        if length >= 2 and any(t in ORG_INNER_WORDS for t in term):
            filtered_count += 1
            continue

        # 접미사 시작 필터: 형태소 분리 오류로 접미사가 term 첫 토큰인 경우
        if length >= 2 and term[0] in SUFFIX_START_TOKENS:
            filtered_count += 1
            continue

        # 인명 블랙리스트 필터
        if surface in PERSON_BLACKLIST or surface_spaced in PERSON_BLACKLIST:
            filtered_count += 1
            continue

        # 일반어 1-gram 필터
        if length == 1 and surface in COMMON_WORD_BLACKLIST:
            filtered_count += 1
            continue

        results.append({
            "term": term,
            "surface": surface,
            "surface_spaced": surface_spaced,
            "length": length,
            "freq": freq[term],
            "doc_freq": doc_freq.get(term, 0),
            "df_ratio": round(doc_freq.get(term, 0) / total_docs, 6),
            "cvalue": round(cv, 4),
            "in_gold": surface in gold_set or surface_spaced in gold_set,
        })

    # C-value 내림차순 정렬
    results.sort(key=lambda x: x["cvalue"], reverse=True)

    with jsonlines.open(out_path, mode="w") as writer:
        for r in results:
            writer.write(r)

    print(f"\n완료: {len(results):,}개 후보 저장 → {out_path}")
    print(f"필터 제거: {filtered_count:,}개 (기관명·인명·일반어)")

    # ── 6. 간단한 분석 출력 ───────────────────────────────────────
    top_n = 30
    unigrams = [r for r in results if r["length"] == 1]
    bigrams  = [r for r in results if r["length"] == 2]
    trigrams = [r for r in results if r["length"] == 3]

    print(f"\n길이별 분포:")
    print(f"  1-gram: {len(unigrams):,}")
    print(f"  2-gram: {len(bigrams):,}")
    print(f"  3-gram: {len(trigrams):,}")
    print(f"  4-gram+: {len([r for r in results if r['length'] >= 4]):,}")

    print(f"\nC-value Top {top_n} (2-gram 이상):")
    multi = [r for r in results if r["length"] >= 2][:top_n]
    for r in multi:
        gold_mark = "★" if r["in_gold"] else "  "
        print(f"  {gold_mark} {r['surface_spaced']:<20} cval={r['cvalue']:7.2f}  freq={r['freq']:5}  df={r['doc_freq']:5}")

    print(f"\nC-value Top {top_n} (1-gram):")
    for r in unigrams[:top_n]:
        gold_mark = "★" if r["in_gold"] else "  "
        print(f"  {gold_mark} {r['surface']:<15} cval={r['cvalue']:7.2f}  freq={r['freq']:5}  df={r['doc_freq']:5}")


if __name__ == "__main__":
    extract()
