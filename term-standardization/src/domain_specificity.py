"""
실험 6: 도메인 특화 지표 계산 (비교 코퍼스 없이)

[계산 지표]
1. NDE  (Normalized Document Entropy)  - 문서 분포 균등도
2. Residual IDF (Church & Gale 1999)   - Poisson 기대값 대비 잔차
3. KL_cluster                          - HDBSCAN 클러스터 집중도
4. Burstiness (Goh & Barabasi 2008)    - 문서 내 반복 등장 경향

[복합 domain_specificity 점수]
높을수록 도메인 특화 용어, 낮을수록 일반어
"""

import math
import collections
import numpy as np
from pathlib import Path
import jsonlines
import yaml
from tqdm import tqdm


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── 1. NDE ────────────────────────────────────────────────────────

def compute_nde(tf_per_doc: dict[str, int]) -> float:
    """
    Normalized Document Entropy.
    tf_per_doc: {doc_id: tf} — 해당 용어가 등장하는 문서들의 TF
    반환: 0(집중) ~ 1(균등)
    """
    total = sum(tf_per_doc.values())
    df = len(tf_per_doc)
    if df <= 1 or total == 0:
        return 0.0

    entropy = 0.0
    for tf in tf_per_doc.values():
        p = tf / total
        if p > 0:
            entropy -= p * math.log(p)

    max_entropy = math.log(df)
    if max_entropy == 0:
        return 0.0
    return entropy / max_entropy


# ── 2. Residual IDF ───────────────────────────────────────────────

def compute_residual_idf(tf: int, df: int, n_docs: int, n_tokens: int) -> float:
    """
    Church & Gale (1999) Residual IDF.
    음수 → 집중 등장(전문어), 양수 → 넓게 퍼짐(일반어)
    """
    if n_tokens == 0 or df == 0:
        return 0.0

    p = tf / n_tokens
    avg_doc_len = n_tokens / n_docs
    expected_df = n_docs * (1 - math.exp(-p * avg_doc_len))
    expected_df = max(expected_df, 0.5)  # 0 방지

    return math.log(df) - math.log(expected_df)


# ── 3. Burstiness ────────────────────────────────────────────────

def compute_burstiness(tf_per_doc: dict[str, int], n_docs: int) -> float:
    """
    Goh & Barabasi (2008) Burstiness.
    -1 (완전 규칙적/일반어) ~ +1 (폭발적/전문어)
    """
    # 미등장 문서는 0으로 포함
    all_tfs = list(tf_per_doc.values()) + [0] * (n_docs - len(tf_per_doc))
    arr = np.array(all_tfs, dtype=float)
    mu = arr.mean()
    sigma = arr.std()
    if mu + sigma == 0:
        return 0.0
    return (sigma - mu) / (sigma + mu)


# ── 4. KL_cluster ────────────────────────────────────────────────

def compute_kl_cluster(cluster_dfs: dict[int, int], df: int, n_clusters: int) -> float:
    """
    용어가 클러스터에 집중되는 정도.
    높을수록 특정 클러스터에 집중(도메인 특화).
    cluster_dfs: {cluster_id: df} — 클러스터별 문서 빈도
    """
    if df == 0 or n_clusters == 0:
        return 0.0

    p_uniform = 1.0 / n_clusters
    kl = 0.0
    for cdf in cluster_dfs.values():
        q = cdf / df
        if q > 0:
            kl += q * math.log(q / p_uniform)
    return max(kl, 0.0)


# ── 메인 ─────────────────────────────────────────────────────────

def compute_domain_specificity(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    processed_dir = Path(cfg["data"]["processed_dir"])
    out_dir       = Path(cfg["data"]["output_dir"])

    print("=== 도메인 특화 지표 계산 (비교 코퍼스 없이) ===\n")

    # ── 데이터 로드 ───────────────────────────────────────────────
    print("[1/5] 데이터 로드 중...")
    with jsonlines.open(processed_dir / "corpus.jsonl") as r:
        docs = list(r)

    with jsonlines.open(out_dir / "candidate_terms.jsonl") as r:
        candidates = list(r)

    with jsonlines.open(out_dir / "semantic_groups.jsonl") as r:
        groups = list(r)

    with jsonlines.open(out_dir / "final_glossary_scored.jsonl") as r:
        glossary = list(r)

    n_docs   = len(docs)
    n_tokens = sum(sum(len(m) for m in doc["morphs"]) for doc in docs)
    print(f"  문서: {n_docs:,}개  토큰: {n_tokens:,}개")

    # ── surface → candidate 매핑 ──────────────────────────────────
    surface_to_cand = {c["surface"]: c for c in candidates}

    # ── 클러스터 정보 구성 ─────────────────────────────────────────
    n_clusters = len([g for g in groups if g["cluster_id"] >= 0 and not g["is_noise"]])
    # canonical → cluster_id
    canon_to_cluster = {}
    for g in groups:
        for m in g.get("members", []):
            canon_to_cluster[m["canonical"]] = g["cluster_id"]

    # ── 문서별 TF 수집 ────────────────────────────────────────────
    print("[2/5] 문서별 TF 수집 중...")

    # 필요한 surface 집합
    target_surfaces = set(e["source_canonical"] for e in glossary)

    # surface → {doc_id: tf}
    surface_doc_tf: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
    # surface → cluster별 df
    surface_cluster_df: dict[str, dict[int, int]] = collections.defaultdict(lambda: collections.defaultdict(int))

    for doc in tqdm(docs, desc="  TF 수집", unit="문서", dynamic_ncols=True, leave=False):
        doc_id = doc["id"]
        # 문서의 클러스터 — gold_terms 기반으로 근사
        doc_clusters = set()
        for term in doc.get("gold_terms", []):
            cid = canon_to_cluster.get(term)
            if cid is not None:
                doc_clusters.add(cid)

        # 형태소에서 n-gram 추출 (1~4gram)
        for morph_sent in doc["morphs"]:
            forms = [m["form"] for m in morph_sent
                     if m["tag"] in ("NNG", "NNP", "NNB", "SL", "XSN")]
            for size in range(1, 5):
                for i in range(len(forms) - size + 1):
                    surface = "".join(forms[i:i+size])
                    if surface in target_surfaces:
                        surface_doc_tf[surface][doc_id] += 1
                        for cid in doc_clusters:
                            surface_cluster_df[surface][cid] += 1

    print(f"  수집된 surface: {len(surface_doc_tf):,}개")

    # ── 지표 계산 ─────────────────────────────────────────────────
    print("[3/5] 지표 계산 중...")

    results = []
    for entry in tqdm(glossary, desc="  지표 계산", unit="항목", dynamic_ncols=True, leave=False):
        src = entry["source_canonical"]
        cand = surface_to_cand.get(src, {})

        tf  = cand.get("freq", entry.get("source_freq", 1))
        df  = cand.get("doc_freq", 1)

        tf_per_doc     = dict(surface_doc_tf.get(src, {}))
        cluster_dfs    = dict(surface_cluster_df.get(src, {}))

        # 각 지표 계산
        nde           = compute_nde(tf_per_doc)
        residual_idf  = compute_residual_idf(tf, df, n_docs, n_tokens)
        burstiness    = compute_burstiness(tf_per_doc, n_docs)
        kl_cluster    = compute_kl_cluster(cluster_dfs, df, max(n_clusters, 1))

        # domain_specificity 복합 점수
        # NDE: 낮을수록 좋음 → (1 - NDE) 사용
        # Residual IDF: 음수일수록 좋음 → clip 후 반전
        # Burstiness: 높을수록 좋음 → (B + 1) / 2 로 0~1 정규화
        # KL_cluster: 높을수록 좋음 → tanh으로 0~1 정규화
        nde_score     = 1.0 - nde
        ridf_score    = max(0.0, 1.0 - max(residual_idf, 0.0))   # 음수일수록 1에 가깝게
        burst_score   = (burstiness + 1.0) / 2.0
        kl_score      = math.tanh(kl_cluster)

        # 가중합 (NDE·Residual이 가장 직접적)
        domain_specificity = (
            0.35 * nde_score +
            0.30 * ridf_score +
            0.20 * burst_score +
            0.15 * kl_score
        )

        entry["domain_metrics"] = {
            "nde":            round(nde, 4),
            "residual_idf":   round(residual_idf, 4),
            "burstiness":     round(burstiness, 4),
            "kl_cluster":     round(kl_cluster, 4),
            "nde_score":      round(nde_score, 4),
            "ridf_score":     round(ridf_score, 4),
            "burst_score":    round(burst_score, 4),
            "kl_score":       round(kl_score, 4),
        }
        entry["domain_specificity"] = round(domain_specificity, 4)

        # 기존 quality_score와 결합한 최종 점수
        entry["final_score"] = round(
            0.6 * entry.get("quality_score", 0.5) +
            0.4 * domain_specificity, 4
        )
        results.append(entry)

    # ── 정렬 및 저장 ──────────────────────────────────────────────
    print("[4/5] 결과 저장 중...")
    results.sort(key=lambda x: x["final_score"], reverse=True)

    out_path = out_dir / "final_glossary_domain_scored.jsonl"
    with jsonlines.open(out_path, mode="w") as w:
        for r in results:
            w.write(r)

    # ── 분석 출력 ─────────────────────────────────────────────────
    print(f"\n[5/5] 완료: {len(results):,}개 → {out_path}\n")

    ds_scores = [r["domain_specificity"] for r in results]
    print(f"domain_specificity 분포:")
    print(f"  평균: {np.mean(ds_scores):.3f}  중앙값: {np.median(ds_scores):.3f}")
    print(f"  상위10%: {np.percentile(ds_scores, 90):.3f}  하위10%: {np.percentile(ds_scores, 10):.3f}")

    print(f"\n=== final_score 상위 30개 ===")
    for r in results[:30]:
        dm = r["domain_metrics"]
        print(f"  {r['canonical']:<22} final={r['final_score']:.3f}"
              f"  qs={r['quality_score']:.3f}  ds={r['domain_specificity']:.3f}"
              f"  nde={dm['nde']:.2f}  ridf={dm['residual_idf']:+.2f}"
              f"  burst={dm['burstiness']:+.2f}  kl={dm['kl_cluster']:.2f}")

    print(f"\n=== 이전에 X 판정된 용어들의 domain_specificity ===")
    x_terms = ['기술개발','빅데이터분석','청년창업','제품개발','수출확대',
               '맞춤형','의심증상발견시즉시','융복합','관련기술평가전문']
    for term in x_terms:
        r = next((r for r in results if r['canonical'] == term), None)
        if r:
            dm = r["domain_metrics"]
            print(f"  {term:<25} ds={r['domain_specificity']:.3f}"
                  f"  nde={dm['nde']:.3f}  ridf={dm['residual_idf']:+.3f}"
                  f"  burst={dm['burstiness']:+.3f}")

    print(f"\n=== 이전에 O 판정된 용어들의 domain_specificity ===")
    o_terms = ['구제역백신','산란계','인공수정','동물복지','가축전염병',
               '병원성조류인플루엔자','예방적살처분','차단방역','가축개량']
    for term in o_terms:
        r = next((r for r in results if r['canonical'] == term), None)
        if r:
            dm = r["domain_metrics"]
            print(f"  {term:<25} ds={r['domain_specificity']:.3f}"
                  f"  nde={dm['nde']:.3f}  ridf={dm['residual_idf']:+.3f}"
                  f"  burst={dm['burstiness']:+.3f}")


if __name__ == "__main__":
    compute_domain_specificity()
