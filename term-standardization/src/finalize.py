"""
7단계: 최종 필터링 및 사전 확정
- final_glossary_v2.jsonl 에서 v2 점수 기반 자동 수락/거부/검토 분류
- final_glossary_filtered.jsonl (자동 수락)
- final_glossary_review.jsonl   (검토 필요)
- 최종 통계 출력
"""

import math
import sys
import numpy as np
from pathlib import Path
import jsonlines
import yaml


ACCEPT_THR = 0.55   # 자동 수락
REJECT_THR = 0.43   # 자동 거부 (나머지는 검토)


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def finalize(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    out_dir = Path(cfg["data"]["output_dir"])

    in_path      = out_dir / "final_glossary_v2.jsonl"
    accept_path  = out_dir / "final_glossary_filtered.jsonl"
    review_path  = out_dir / "final_glossary_review.jsonl"

    with jsonlines.open(in_path) as r:
        glossary = list(r)

    accepted, rejected, review = [], [], []
    for e in glossary:
        s = e.get("final_score_v2", e.get("quality_score", 0))
        if s >= ACCEPT_THR:
            e["auto_decision"] = "accept"
            accepted.append(e)
        elif s < REJECT_THR:
            e["auto_decision"] = "reject"
            rejected.append(e)
        else:
            e["auto_decision"] = "review"
            review.append(e)

    with jsonlines.open(accept_path, mode="w") as w:
        for e in accepted:
            w.write(e)

    with jsonlines.open(review_path, mode="w") as w:
        for e in review:
            w.write(e)

    total = len(glossary)
    print(f"=== 최종 필터링 결과 ===")
    print(f"임계값: accept>={ACCEPT_THR}  reject<{REJECT_THR}")
    print(f"  자동 수락: {len(accepted):,}개 ({len(accepted)/total*100:.1f}%) → {accept_path}")
    print(f"  자동 거부: {len(rejected):,}개 ({len(rejected)/total*100:.1f}%)")
    print(f"  검토 필요: {len(review):,}개 ({len(review)/total*100:.1f}%) → {review_path}")
    print()

    scores = [e.get("final_score_v2", 0) for e in accepted]
    print(f"수락 용어 v2점수: 평균={np.mean(scores):.3f}  최소={min(scores):.3f}  최대={max(scores):.3f}")
    print()

    print("수락 용어 상위 20개:")
    for e in accepted[:20]:
        print(f"  {e['canonical']:<22} v2={e.get('final_score_v2',0):.3f}"
              f"  w={e.get('weirdness',0):.1f}")


if __name__ == "__main__":
    finalize()
