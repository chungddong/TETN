"""
3단계: 의미 클러스터링 (Semantic Clustering)
- surface_clusters를 입력으로 받아 의미 기반 그룹핑
- 임베딩: ko-sroberta-multitask (문맥 포함)
- 차원축소: UMAP
- 클러스터링: HDBSCAN

[설계 원칙]
- 2단계 surface cluster가 이미 묶인 것은 하나의 단위로 취급
- 임베딩 시 canonical surface만 사용 (variants 제외 — 중복 방지)
- CPU only 환경이므로 배치 임베딩 + 진행바 필수
- 파생어 과병합 클러스터(variants 10개+)는 canonical만 임베딩에 사용
  → 의미 기반으로 더 작은 그룹으로 재분리될 수 있음
"""

import collections
from pathlib import Path
import numpy as np
import jsonlines
import yaml
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import umap
import hdbscan


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def embed_terms(
    terms: list[str],
    model_name: str,
    batch_size: int = 256,
) -> np.ndarray:
    """용어 리스트를 임베딩 벡터로 변환. BGE-M3와 SentenceTransformer 모두 지원."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  사용 디바이스: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    # SentenceTransformer (BGE-M3 포함 모두 지원)
    model = SentenceTransformer(model_name, device=device)
    all_embeddings = []
    for i in tqdm(range(0, len(terms), batch_size), desc="임베딩", unit="배치", dynamic_ncols=True):
        batch = terms[i: i + batch_size]
        vecs = model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
        all_embeddings.append(vecs)
    return np.vstack(all_embeddings)


def reduce_dimensions(
    embeddings: np.ndarray,
    n_components: int,
    n_neighbors: int,
    random_state: int = 42,
) -> np.ndarray:
    """UMAP으로 차원축소."""
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=0.0,
        metric="cosine",
        random_state=random_state,
    )
    print(f"  UMAP 차원축소: {embeddings.shape[1]}d → {n_components}d ...")
    reduced = reducer.fit_transform(embeddings)
    print(f"  완료: {reduced.shape}")
    return reduced


def run_hdbscan(
    reduced: np.ndarray,
    min_cluster_size: int,
) -> np.ndarray:
    """HDBSCAN 클러스터링. -1은 노이즈(미분류)."""
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=1,
        metric="euclidean",
        cluster_selection_method="eom",
    )
    labels = clusterer.fit_predict(reduced)
    return labels


def cluster(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    out_dir = Path(cfg["data"]["output_dir"])

    model_name     = cfg["clustering"]["embedding_model"]
    n_components   = cfg["clustering"]["umap_n_components"]
    n_neighbors    = cfg["clustering"]["umap_n_neighbors"]
    min_cluster_sz = cfg["clustering"]["hdbscan_min_cluster_size"]

    in_path  = out_dir / "surface_clusters.jsonl"
    # 모델별 결과 파일 분리 (비교 실험용)
    model_tag = model_name.split("/")[-1].lower().replace("-", "_")
    out_path = out_dir / f"semantic_groups_{model_tag}.jsonl"

    print(f"입력: {in_path}")
    with jsonlines.open(in_path) as r:
        surface_clusters = list(r)
    print(f"surface cluster 수: {len(surface_clusters):,}")

    # ── 1. 임베딩 대상 준비 ────────────────────────────────────────
    # 1-gram은 문맥 없이 단독 임베딩 시 의미가 모호 → 클러스터링 제외
    # 2-gram 이상만 클러스터링 대상으로 삼고, 1-gram은 별도 singleton으로 유지
    multi_clusters = [c for c in surface_clusters if c["length"] >= 2]
    single_clusters = [c for c in surface_clusters if c["length"] < 2]
    print(f"  클러스터링 대상 (2-gram+): {len(multi_clusters):,}개")
    print(f"  1-gram (별도 유지): {len(single_clusters):,}개")

    canonicals = []
    for c in multi_clusters:
        text = c["canonical"]
        # variants 중 공백 포함된 가장 짧은 형태 우선 (임베딩 품질)
        spaced = [v for v in c["variants"] if " " in v]
        if spaced:
            text = min(spaced, key=len)
        canonicals.append(text[:50])

    print(f"\n[1/4] 임베딩 생성 중... (모델: {model_name})")
    embeddings = embed_terms(canonicals, model_name, batch_size=256)
    print(f"  임베딩 shape: {embeddings.shape}")

    # ── 2. UMAP 차원축소 ──────────────────────────────────────────
    print(f"\n[2/4] UMAP 차원축소 중...")
    reduced = reduce_dimensions(embeddings, n_components, n_neighbors)

    # ── 3. HDBSCAN 클러스터링 ────────────────────────────────────
    print(f"\n[3/4] HDBSCAN 클러스터링 중... (min_cluster_size={min_cluster_sz})")
    labels = run_hdbscan(reduced, min_cluster_sz)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = int((labels == -1).sum())
    print(f"  클러스터 수: {n_clusters}")
    print(f"  노이즈(미분류): {n_noise}")

    # ── 4. 결과 구성 ─────────────────────────────────────────────
    print(f"\n[4/4] 결과 저장 중...")

    # label별로 surface cluster 묶기 (multi-gram만)
    label_to_items: dict[int, list] = collections.defaultdict(list)
    for i, (sc, label) in enumerate(zip(multi_clusters, labels)):
        label_to_items[int(label)].append({
            "surface_cluster": sc,
            "embedding_text": canonicals[i],
            "umap_coords": reduced[i].tolist(),
        })

    semantic_groups = []
    for label, items in sorted(label_to_items.items()):
        is_noise = label == -1

        # 그룹 내 전체 surface variants
        all_variants = []
        for item in items:
            all_variants.extend(item["surface_cluster"]["variants"])
        all_variants = sorted(set(all_variants))

        # 대표형: max_cvalue 기준
        best = max(items, key=lambda x: x["surface_cluster"]["max_cvalue"])
        canonical = best["surface_cluster"]["canonical"]
        max_cvalue = max(x["surface_cluster"]["max_cvalue"] for x in items)
        total_freq = sum(x["surface_cluster"]["total_freq"] for x in items)
        in_gold = any(x["surface_cluster"]["in_gold"] for x in items)

        semantic_groups.append({
            "cluster_id": label,
            "is_noise": is_noise,
            "canonical": canonical,
            "variants": all_variants,
            "surface_cluster_count": len(items),
            "total_freq": total_freq,
            "max_cvalue": round(max_cvalue, 4),
            "in_gold": in_gold,
            "members": [
                {
                    "canonical": x["surface_cluster"]["canonical"],
                    "max_cvalue": x["surface_cluster"]["max_cvalue"],
                    "total_freq": x["surface_cluster"]["total_freq"],
                    "embedding_text": x["embedding_text"],
                }
                for x in items
            ],
        })

    # 1-gram singleton 그룹 추가 (클러스터링 미대상 — 별도 유지)
    for sc in single_clusters:
        semantic_groups.append({
            "cluster_id": -2,           # -2: 1-gram 별도 유지
            "is_noise": False,
            "canonical": sc["canonical"],
            "variants": sc["variants"],
            "surface_cluster_count": 1,
            "total_freq": sc["total_freq"],
            "max_cvalue": sc["max_cvalue"],
            "in_gold": sc["in_gold"],
            "members": [{"canonical": sc["canonical"],
                         "max_cvalue": sc["max_cvalue"],
                         "total_freq": sc["total_freq"],
                         "embedding_text": sc["canonical"]}],
        })

    # max_cvalue 내림차순 정렬 (노이즈는 뒤로, 1-gram은 마지막)
    semantic_groups.sort(key=lambda x: (x["cluster_id"] == -2, x["is_noise"], -x["max_cvalue"]))

    with jsonlines.open(out_path, mode="w") as w:
        for g in semantic_groups:
            w.write(g)

    # ── 요약 출력 ────────────────────────────────────────────────
    non_noise = [g for g in semantic_groups if not g["is_noise"]]
    noise_grp  = [g for g in semantic_groups if g["is_noise"]]

    print(f"\n완료: {len(semantic_groups):,}개 그룹 → {out_path}")
    print(f"  의미 클러스터: {len(non_noise):,}개")
    print(f"  노이즈(싱글턴 포함): {len(noise_grp[0]['members']) if noise_grp else 0:,}개 surface cluster")

    print(f"\n의미 클러스터 Top 20 (cvalue 기준):")
    for g in non_noise[:20]:
        member_names = [m["canonical"] for m in g["members"][:4]]
        more = f" 외 {len(g['members'])-4}개" if len(g['members']) > 4 else ""
        print(f"  [{g['cluster_id']:3d}] {g['canonical']:<20} | "
              f"멤버:{g['surface_cluster_count']}개 | cval={g['max_cvalue']:7.2f} | "
              f"구성: {', '.join(member_names)}{more}")


if __name__ == "__main__":
    cluster()
