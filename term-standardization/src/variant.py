"""
2단계: 표면 변형 탐지 (Surface Variant Detection)
- 같은 용어의 다른 표기를 묶어 surface_cluster를 생성
- 규칙 기반 정규화 → edit distance 보조

[처리하는 변형 유형]
1. 띄어쓰기 변이    : '병원 성' ↔ '병원성', '스마트 팜' ↔ '스마트팜'
2. 조사/접미사 분리  : '산란 계' ↔ '산란계', '가루 쌀' ↔ '가루쌀'
3. 외래어 표기 변이  : 'AI' ↔ '조류인플루엔자' (별도 사전 필요 — 현재는 스킵)
4. 한자-한글 변이   : 향후 확장

[설계 원칙]
- 1차: 정규화(공백 제거) 후 surface가 같으면 무조건 같은 클러스터
- 2차: edit distance ≤ threshold인 쌍을 클러스터 후보로 추가
- 과도한 병합 방지: 길이 차이가 큰 쌍은 distance가 작아도 제외
"""

import re
import collections
from pathlib import Path
import jsonlines
import yaml
from tqdm import tqdm
import Levenshtein


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── 정규화 함수들 ─────────────────────────────────────────────────

def normalize_space(surface: str) -> str:
    """공백 완전 제거 — 띄어쓰기 변이 통합의 핵심"""
    return re.sub(r"\s+", "", surface)


def normalize_for_compare(surface: str) -> str:
    """비교용 정규화: 공백 제거 + 소문자 + 전각→반각"""
    s = normalize_space(surface)
    s = s.lower()
    # 전각 영문/숫자 → 반각
    s = "".join(
        chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else c
        for c in s
    )
    return s


# ── Union-Find (클러스터 병합용) ──────────────────────────────────

class UnionFind:
    def __init__(self):
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        if x not in self.parent:
            self.parent[x] = x
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int):
        px, py = self.find(x), self.find(y)
        if px != py:
            self.parent[px] = py

    def groups(self, items: list) -> dict[int, list]:
        result = collections.defaultdict(list)
        for item in items:
            result[self.find(item)].append(item)
        return dict(result)


# ── 주요 로직 ─────────────────────────────────────────────────────

def detect_variants(
    candidates: list[dict],
    edit_threshold: int = 2,
    max_len_diff: int = 2,
) -> list[dict]:
    """
    후보 목록에서 surface variant를 탐지하여 클러스터로 묶기.

    반환: 클러스터 목록
    [
      {
        "canonical": "병원성조류인플루엔자",   # 대표형 (빈도 최고 surface)
        "variants": ["병원 성 조류 인플루엔자", "병원성조류인플루엔자", ...],
        "normalized": "병원성조류인플루엔자",   # 정규화된 키
        "total_freq": 1200,
        "max_cvalue": 778.52,
        "merge_reason": "space_normalization",  # 병합 이유
      },
      ...
    ]
    """
    n = len(candidates)
    uf = UnionFind()

    # surface → index 매핑
    surface_to_idx: dict[str, int] = {c["surface"]: i for i, c in enumerate(candidates)}
    spaced_to_idx: dict[str, int] = {c["surface_spaced"]: i for i, c in enumerate(candidates)}

    # ── 1차: 공백 정규화로 동일해지는 쌍 병합 ─────────────────────
    norm_to_indices: dict[str, list[int]] = collections.defaultdict(list)
    for i, c in enumerate(candidates):
        key = normalize_for_compare(c["surface"])
        norm_to_indices[key].append(i)
        key2 = normalize_for_compare(c["surface_spaced"])
        if key2 != key:
            norm_to_indices[key2].append(i)

    space_merged = 0
    for key, indices in norm_to_indices.items():
        unique = list(dict.fromkeys(indices))  # 순서 유지 dedup
        if len(unique) > 1:
            for j in range(1, len(unique)):
                uf.union(unique[0], unique[j])
                space_merged += 1

    # ── 2차: edit distance 기반 유사 쌍 병합 ──────────────────────
    # 길이별로 그룹화하여 비교 대상 제한 (전체 pairwise는 O(n²)로 너무 느림)
    by_length: dict[int, list[int]] = collections.defaultdict(list)
    for i, c in enumerate(candidates):
        norm = normalize_for_compare(c["surface"])
        by_length[len(norm)].append(i)

    edit_merged = 0
    for length, indices in tqdm(by_length.items(), desc="edit distance", unit="길이그룹", dynamic_ncols=True, leave=False):
        # 짧은 단어(4글자 이하)는 edit distance 병합 안 함
        # 한글 2글자끼리는 모두 dist=2 → 전체 연결 위험
        if length <= 4:
            continue

        compare_indices = indices[:]
        for dl in range(1, max_len_diff + 1):
            compare_indices += by_length.get(length + dl, [])

        # 그룹이 너무 크면 c-value 상위만 비교 (성능 보호)
        if len(compare_indices) > 500:
            compare_indices = sorted(compare_indices, key=lambda i: candidates[i]["cvalue"], reverse=True)[:500]

        for a in range(len(compare_indices)):
            for b in range(a + 1, len(compare_indices)):
                ia, ib = compare_indices[a], compare_indices[b]
                if uf.find(ia) == uf.find(ib):
                    continue

                na = normalize_for_compare(candidates[ia]["surface"])
                nb = normalize_for_compare(candidates[ib]["surface"])

                len_diff = abs(len(na) - len(nb))
                if len_diff > max_len_diff:
                    continue

                dist = Levenshtein.distance(na, nb)

                # 비율 기반 추가 조건: 짧은 쪽 길이 대비 edit distance가 20% 이하
                shorter = min(len(na), len(nb))
                if dist > 0 and dist <= edit_threshold and dist / shorter <= 0.2:
                    uf.union(ia, ib)
                    edit_merged += 1

    print(f"  공백 정규화 병합: {space_merged}쌍")
    print(f"  edit distance 병합: {edit_merged}쌍")

    # ── canonical 선정 함수 ───────────────────────────────────────

    def select_canonical(member_cands: list[dict]) -> str:
        """
        C-Value + Prefix Coverage 하이브리드로 대표형 선정.

        1단계: C-Value 기준 상위 후보로 범위 축소
               (C-Value가 낮은 파생 복합어는 자동 제외)
        2단계: 후보 중 prefix_coverage 점수 계산
               prefix_coverage = 다른 멤버 surface 중 이 surface를 prefix로 갖는 비율
        3단계: prefix_coverage 최고 → 동점 시 C-Value 높은 것 → 동점 시 짧은 것
        """
        if len(member_cands) == 1:
            return normalize_space(member_cands[0]["surface"])

        # 모든 surface (붙여쓰기) 수집
        surfaces = [normalize_space(c["surface"]) for c in member_cands]
        cvalue_map = {normalize_space(c["surface"]): c["cvalue"] for c in member_cands}
        freq_map   = {normalize_space(c["surface"]): c["freq"]   for c in member_cands}

        # 1단계: C-Value 상위 50% 후보로 축소 (단, 최소 1개 보장)
        sorted_by_cv = sorted(surfaces, key=lambda s: cvalue_map[s], reverse=True)
        top_n = max(1, len(sorted_by_cv) // 2)
        candidates_pool = sorted_by_cv[:top_n]

        # 2단계: prefix coverage 계산
        def prefix_coverage(s: str) -> float:
            covered = sum(1 for other in surfaces if other != s and other.startswith(s))
            return covered / max(len(surfaces) - 1, 1)

        # 3단계: 복합 점수로 최종 선정
        # prefix_coverage를 1순위, C-Value 정규화를 2순위, 길이 역수를 3순위
        max_cv = max(cvalue_map[s] for s in candidates_pool) or 1.0

        def score(s: str) -> tuple:
            pc   = prefix_coverage(s)
            cv_n = cvalue_map[s] / max_cv
            len_score = 1 / (len(s) + 1)  # 짧을수록 유리 (동점 시)
            return (pc, cv_n, len_score)

        best = max(candidates_pool, key=score)
        return best

    # ── 클러스터 구성 ─────────────────────────────────────────────
    groups = uf.groups(list(range(n)))
    clusters = []

    for root, members in groups.items():
        member_cands = [candidates[i] for i in members]

        # 대표형 선정: C-Value + Prefix Coverage 하이브리드
        # - C-Value: 더 긴 파생 복합어에 포함된 빈도를 보정 → 핵심 용어가 높게 나옴
        # - Prefix Coverage: C-Value 동점 시 다른 variants를 더 많이 포함하는 짧은 것 우선
        # → "역학조사등선제" 대신 "역학조사"가 canonical이 됨
        canonical = select_canonical(member_cands)

        all_surfaces = []
        for c in member_cands:
            all_surfaces.append(c["surface"])
            spaced = c["surface_spaced"]
            if spaced not in all_surfaces:
                all_surfaces.append(spaced)

        total_freq = sum(c["freq"] for c in member_cands)
        max_cvalue = max(c["cvalue"] for c in member_cands)
        in_gold = any(c["in_gold"] for c in member_cands)

        # 병합 이유 추론
        if len(members) == 1:
            reason = "singleton"
        else:
            norms = set(normalize_for_compare(c["surface"]) for c in member_cands)
            if len(norms) == 1:
                reason = "space_normalization"
            else:
                reason = "edit_distance"

        clusters.append({
            "canonical": canonical,
            "variants": sorted(set(all_surfaces)),
            "normalized": normalize_for_compare(canonical),
            "length": max(c["length"] for c in member_cands),
            "member_count": len(members),
            "total_freq": total_freq,
            "max_cvalue": round(max_cvalue, 4),
            "in_gold": in_gold,
            "merge_reason": reason,
        })

    # max_cvalue 내림차순 정렬
    clusters.sort(key=lambda x: x["max_cvalue"], reverse=True)
    return clusters


def detect(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    out_dir = Path(cfg["data"]["output_dir"])
    edit_threshold = cfg["variant"]["edit_distance_threshold"]

    in_path = out_dir / "candidate_terms.jsonl"
    out_path = out_dir / "surface_clusters.jsonl"

    print(f"입력: {in_path}")
    with jsonlines.open(in_path) as r:
        candidates = list(r)
    print(f"후보 수: {len(candidates):,}")

    print("\n[1/2] variant 탐지 중...")
    clusters = detect_variants(candidates, edit_threshold=edit_threshold)

    print("\n[2/2] 결과 저장 중...")
    with jsonlines.open(out_path, mode="w") as w:
        for c in clusters:
            w.write(c)

    # ── 결과 요약 ─────────────────────────────────────────────────
    singletons = [c for c in clusters if c["member_count"] == 1]
    merged = [c for c in clusters if c["member_count"] > 1]
    space_merged = [c for c in merged if c["merge_reason"] == "space_normalization"]
    edit_merged_clusters = [c for c in merged if c["merge_reason"] == "edit_distance"]

    print(f"\n완료: {len(clusters):,}개 클러스터 → {out_path}")
    print(f"  싱글턴(병합 없음): {len(singletons):,}개")
    print(f"  병합된 클러스터:   {len(merged):,}개")
    print(f"    - 공백 정규화:   {len(space_merged):,}개")
    print(f"    - edit distance: {len(edit_merged_clusters):,}개")

    print(f"\n공백 정규화 병합 Top 20:")
    for c in space_merged[:20]:
        print(f"  {c['canonical']:<25} variants={c['variants']}  freq={c['total_freq']}")

    print(f"\nedit distance 병합 Top 20:")
    for c in edit_merged_clusters[:20]:
        print(f"  {c['canonical']:<25} variants={c['variants']}  freq={c['total_freq']}")


if __name__ == "__main__":
    detect()
