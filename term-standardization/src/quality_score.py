"""
실험 4: 객관적 품질 지표 계산기
LLM confidence(과신 편향, 신뢰 불가)를 대체하는 공식 기반 품질 지표 계산

[계산 지표]
1. C-value (이미 있음 — 정규화만 적용)
2. PMI (Pointwise Mutual Information) — 2-gram 이상 복합어 결합강도
3. df_specificity = 1 - df_ratio — 일반어 패널티 (전체 문서에 고르게 퍼진 단어는 낮음)
4. intra_cohesion — 클러스터 내 멤버 임베딩 평균 cosine similarity
5. hdbscan_strength — HDBSCAN membership strength (클러스터 소속 확신도)

[복합 quality_score]
quality_score = w1*norm(cvalue) + w2*pmi + w3*df_specificity + w4*intra_cohesion + w5*hdbscan_strength
기본 가중치: 균등 (각 0.2) — 이후 상관관계 분석으로 조정 가능
"""

import math
import collections
import numpy as np
from pathlib import Path
import jsonlines
import yaml
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import torch


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── 1. PMI 계산 ───────────────────────────────────────────────────

def compute_pmi(corpus_path: Path, candidates: list[dict]) -> dict[str, float]:
    """
    2-gram 이상 후보 용어의 PMI 계산.
    PMI(w1,w2,...,wn) = log P(w1w2...wn) / (P(w1)*P(w2)*...*P(wn))
    corpus에서 단어 빈도와 n-gram 빈도를 직접 계산.
    """
    print("[PMI] 단어 빈도 수집 중...")

    unigram_freq: dict[str, int] = collections.Counter()
    total_tokens = 0

    with jsonlines.open(corpus_path) as r:
        for doc in tqdm(r, desc="  PMI 빈도 수집", unit="문서", dynamic_ncols=True, leave=False):
            for morph_sent in doc["morphs"]:
                for m in morph_sent:
                    if m["tag"] in ("NNG", "NNP", "NNB", "SL"):
                        unigram_freq[m["form"]] += 1
                        total_tokens += 1

    pmi_scores: dict[str, float] = {}
    for cand in candidates:
        term = tuple(cand["term"])
        if len(term) < 2:
            pmi_scores[cand["surface"]] = 0.0
            continue

        ngram_freq = cand["freq"]
        # PMI = log2( P(ngram) / prod(P(wi)) )
        p_ngram = ngram_freq / total_tokens
        p_parts = 1.0
        for w in term:
            p_w = unigram_freq.get(w, 1) / total_tokens
            p_parts *= p_w

        if p_parts > 0 and p_ngram > 0:
            pmi = math.log2(p_ngram / p_parts)
        else:
            pmi = 0.0

        pmi_scores[cand["surface"]] = round(pmi, 4)

    return pmi_scores


# ── 2. 클러스터 응집도 계산 ──────────────────────────────────────

def compute_intra_cohesion(
    groups: list[dict],
    model_name: str,
) -> dict[int, float]:
    """
    각 클러스터의 멤버 임베딩 간 평균 cosine similarity.
    싱글턴(멤버 1개)은 1.0으로 처리.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)

    cohesion_scores: dict[int, float] = {}
    cluster_groups = [g for g in groups if g["cluster_id"] >= 0 and not g["is_noise"] and g["surface_cluster_count"] >= 2]

    print(f"[응집도] {len(cluster_groups)}개 클러스터 임베딩 계산 중...")

    # 멤버 텍스트 수집
    all_texts = []
    group_member_indices = []  # (start, end) per group
    for g in cluster_groups:
        start = len(all_texts)
        for m in g["members"]:
            all_texts.append(m["canonical"][:50])
        group_member_indices.append((start, len(all_texts)))

    # 배치 임베딩
    embeddings = model.encode(
        all_texts, batch_size=256, show_progress_bar=False,
        convert_to_numpy=True, normalize_embeddings=True
    )

    for g, (start, end) in zip(cluster_groups, group_member_indices):
        vecs = embeddings[start:end]
        if len(vecs) < 2:
            cohesion_scores[g["cluster_id"]] = 1.0
            continue
        # 정규화된 벡터끼리 내적 = cosine similarity
        sim_matrix = vecs @ vecs.T
        # 대각선 제외 평균
        n = len(vecs)
        off_diag = (sim_matrix.sum() - np.trace(sim_matrix)) / (n * (n - 1))
        cohesion_scores[g["cluster_id"]] = round(float(off_diag), 4)

    # 싱글턴/1-gram은 1.0
    for g in groups:
        if g["cluster_id"] not in cohesion_scores:
            cohesion_scores[g["cluster_id"]] = 1.0

    return cohesion_scores


# ── 3. HDBSCAN membership strength ───────────────────────────────

def compute_hdbscan_strength(
    groups: list[dict],
    surface_clusters: list[dict],
    model_name: str,
    n_components: int,
    n_neighbors: int,
) -> dict[int, float]:
    """
    HDBSCAN을 재실행하여 각 포인트의 membership strength 추출.
    클러스터의 평균 strength를 해당 클러스터 점수로 사용.
    """
    import umap
    import hdbscan as hdbscan_lib

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)

    multi_clusters = [c for c in surface_clusters if c["length"] >= 2]
    canonicals = []
    for c in multi_clusters:
        spaced = [v for v in c["variants"] if " " in v]
        text = min(spaced, key=len) if spaced else c["canonical"]
        canonicals.append(text[:50])

    print(f"[HDBSCAN strength] {len(canonicals)}개 임베딩 중...")
    embeddings = model.encode(
        canonicals, batch_size=256, show_progress_bar=False,
        convert_to_numpy=True
    )

    print("  UMAP 차원축소 중...")
    reducer = umap.UMAP(
        n_components=n_components, n_neighbors=n_neighbors,
        min_dist=0.0, metric="cosine", random_state=42
    )
    reduced = reducer.fit_transform(embeddings)

    print("  HDBSCAN 재실행 중...")
    clusterer = hdbscan_lib.HDBSCAN(
        min_cluster_size=5, min_samples=1,
        metric="euclidean", cluster_selection_method="eom"
    )
    clusterer.fit(reduced)
    labels = clusterer.labels_
    strengths = clusterer.probabilities_

    # surface cluster canonical → index
    sc_canonical_to_idx = {c["canonical"]: i for i, c in enumerate(multi_clusters)}

    strength_scores: dict[int, float] = {}
    for g in groups:
        if g["cluster_id"] < 0:
            strength_scores[g["cluster_id"]] = 1.0
            continue
        member_strengths = []
        for m in g["members"]:
            idx = sc_canonical_to_idx.get(m["canonical"])
            if idx is not None and idx < len(strengths):
                member_strengths.append(strengths[idx])
        if member_strengths:
            strength_scores[g["cluster_id"]] = round(float(np.mean(member_strengths)), 4)
        else:
            strength_scores[g["cluster_id"]] = 0.5

    return strength_scores


# ── 4. 복합 quality_score ─────────────────────────────────────────

def minmax_norm(values: list[float]) -> list[float]:
    mn, mx = min(values), max(values)
    if mx == mn:
        return [0.5] * len(values)
    return [(v - mn) / (mx - mn) for v in values]


def compute_quality_scores(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    out_dir = Path(cfg["data"]["output_dir"])
    processed_dir = Path(cfg["data"]["processed_dir"])
    model_name = cfg["clustering"]["embedding_model"]
    n_components = cfg["clustering"]["umap_n_components"]
    n_neighbors = cfg["clustering"]["umap_n_neighbors"]

    print("=== 객관적 품질 지표 계산 시작 ===\n")

    # 데이터 로드
    with jsonlines.open(out_dir / "candidate_terms.jsonl") as r:
        candidates = list(r)
    with jsonlines.open(out_dir / "surface_clusters.jsonl") as r:
        surface_clusters = list(r)
    with jsonlines.open(out_dir / "semantic_groups.jsonl") as r:
        groups = list(r)
    with jsonlines.open(out_dir / "final_glossary.jsonl") as r:
        glossary = list(r)

    # surface → candidate 매핑
    surface_to_cand = {c["surface"]: c for c in candidates}
    # cluster_id → group 매핑
    id_to_group = {g["cluster_id"]: g for g in groups}

    # ── 1. PMI ────────────────────────────────────────────────────
    pmi_scores = compute_pmi(processed_dir / "corpus.jsonl", candidates)
    print(f"  PMI 계산 완료: {len(pmi_scores):,}개\n")

    # ── 2. 클러스터 응집도 ────────────────────────────────────────
    cohesion_scores = compute_intra_cohesion(groups, model_name)
    print(f"  응집도 계산 완료\n")

    # ── 3. HDBSCAN strength ───────────────────────────────────────
    strength_scores = compute_hdbscan_strength(
        groups, surface_clusters, model_name, n_components, n_neighbors
    )
    print(f"  HDBSCAN strength 계산 완료\n")

    # ── 4. 복합 점수 계산 및 저장 ─────────────────────────────────
    print("[quality_score] 복합 점수 계산 중...")

    enriched = []
    for entry in glossary:
        cid = entry.get("cluster_id", -1)
        src_surface = entry.get("source_canonical", entry["canonical"])
        cand = surface_to_cand.get(src_surface, {})

        # 각 지표 수집
        cvalue = entry.get("source_cvalue", cand.get("cvalue", 0.0))
        freq   = entry.get("source_freq",  cand.get("freq", 1))
        df_ratio = cand.get("df_ratio", 0.5)

        pmi    = pmi_scores.get(src_surface, 0.0)
        cohesion = cohesion_scores.get(cid, 1.0)
        strength = strength_scores.get(cid, 0.5)
        df_spec  = round(1.0 - df_ratio, 4)  # 일반어 패널티

        entry["metrics"] = {
            "cvalue":       round(cvalue, 4),
            "pmi":          pmi,
            "df_specificity": df_spec,
            "intra_cohesion": cohesion,
            "hdbscan_strength": strength,
        }
        enriched.append(entry)

    # cvalue 정규화 (전체 범위 기준)
    cvalues = [e["metrics"]["cvalue"] for e in enriched]
    pmis    = [e["metrics"]["pmi"] for e in enriched]
    norm_cv = minmax_norm(cvalues)
    norm_pmi = minmax_norm(pmis)

    # 복합 점수 (상관관계 분석 기반 조정 가중치)
    # - hdbscan_strength(0.749), cvalue(0.605), cohesion(0.572) 강한 양의 상관
    # - pmi(-0.138), df_specificity(-0.276): 단일 도메인 코퍼스에서 역효과 → 최소화
    W = {"cvalue": 0.30, "pmi": 0.05, "df_specificity": 0.05,
         "intra_cohesion": 0.25, "hdbscan_strength": 0.35}

    for i, entry in enumerate(enriched):
        m = entry["metrics"]
        score = (
            W["cvalue"]           * norm_cv[i] +
            W["pmi"]              * norm_pmi[i] +
            W["df_specificity"]   * m["df_specificity"] +
            W["intra_cohesion"]   * m["intra_cohesion"] +
            W["hdbscan_strength"] * m["hdbscan_strength"]
        )
        entry["quality_score"] = round(score, 4)

    # quality_score 내림차순 정렬
    enriched.sort(key=lambda x: x["quality_score"], reverse=True)

    out_path = out_dir / "final_glossary_scored.jsonl"
    with jsonlines.open(out_path, mode="w") as w:
        for e in enriched:
            w.write(e)

    # ── 결과 분석 ──────────────────────────────────────────────────
    scores = [e["quality_score"] for e in enriched]
    print(f"\n=== 완료: {len(enriched):,}개 → {out_path} ===")
    print(f"\n[quality_score 분포]")
    print(f"  평균:  {np.mean(scores):.3f}")
    print(f"  중앙값: {np.median(scores):.3f}")
    print(f"  상위10%: {np.percentile(scores, 90):.3f}")
    print(f"  하위10%: {np.percentile(scores, 10):.3f}")

    print(f"\n[상위 20개 - 고품질 후보]")
    for e in enriched[:20]:
        m = e["metrics"]
        print(f"  {e['canonical']:<22} score={e['quality_score']:.3f}"
              f"  cv={m['cvalue']:6.1f}  pmi={m['pmi']:5.2f}"
              f"  df_s={m['df_specificity']:.2f}  coh={m['intra_cohesion']:.2f}"
              f"  str={m['hdbscan_strength']:.2f}")

    print(f"\n[하위 20개 - 저품질 후보]")
    for e in enriched[-20:]:
        m = e["metrics"]
        print(f"  {e['canonical']:<22} score={e['quality_score']:.3f}"
              f"  cv={m['cvalue']:6.1f}  pmi={m['pmi']:5.2f}"
              f"  df_s={m['df_specificity']:.2f}  coh={m['intra_cohesion']:.2f}"
              f"  str={m['hdbscan_strength']:.2f}")

    # 지표 간 상관관계
    import pandas as pd
    df = pd.DataFrame([{
        "quality_score": e["quality_score"],
        "cvalue_norm":   norm_cv[i],
        "pmi_norm":      norm_pmi[i],
        "df_specificity": e["metrics"]["df_specificity"],
        "intra_cohesion": e["metrics"]["intra_cohesion"],
        "hdbscan_strength": e["metrics"]["hdbscan_strength"],
    } for i, e in enumerate(enriched)])

    print(f"\n[지표 간 상관관계 (Pearson)]")
    corr = df.corr()
    print(corr.to_string())

    # 상관관계 저장
    corr.to_csv(out_dir / "quality_score_correlation.csv")
    print(f"\n상관관계 저장 → {out_dir / 'quality_score_correlation.csv'}")


if __name__ == "__main__":
    compute_quality_scores()
