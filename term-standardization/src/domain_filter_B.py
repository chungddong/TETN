"""
방향 B: KL_cluster 임계값 기반 도메인 필터
이미 계산된 domain_metrics의 kl_cluster를 단독으로 활용
임계값 탐색 → O/X 판정과의 상관 검증
"""

import json
import numpy as np
import jsonlines
import sys, io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


def evaluate_kl_threshold(results, user_eval, threshold):
    """임계값 기준 필터 성능 평가."""
    tp = fp = tn = fn = 0
    for r in results:
        ev = user_eval.get(r["canonical"])
        if not ev or ev["acceptance"] not in ("O", "X"):
            continue
        kl = r["domain_metrics"]["kl_cluster"]
        pred_domain = kl >= threshold          # 도메인어로 예측
        actual_domain = ev["acceptance"] == "O"

        if pred_domain and actual_domain:     tp += 1
        elif pred_domain and not actual_domain: fp += 1
        elif not pred_domain and not actual_domain: tn += 1
        else:                                 fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return {"threshold": threshold, "precision": precision, "recall": recall,
            "f1": f1, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def main():
    with jsonlines.open("data/output/final_glossary_domain_scored.jsonl") as r:
        results = list(r)

    with open("data/output/phase4_review_results.json", encoding="utf-8") as f:
        user_eval = json.load(f)

    # kl_cluster 분포 파악
    kl_vals = [r["domain_metrics"]["kl_cluster"] for r in results]
    eval_kl_o = [r["domain_metrics"]["kl_cluster"] for r in results
                 if user_eval.get(r["canonical"], {}).get("acceptance") == "O"]
    eval_kl_x = [r["domain_metrics"]["kl_cluster"] for r in results
                 if user_eval.get(r["canonical"], {}).get("acceptance") == "X"]

    print("=== kl_cluster 분포 ===")
    print(f"전체: 평균={np.mean(kl_vals):.2f}  중앙값={np.median(kl_vals):.2f}  std={np.std(kl_vals):.2f}")
    print(f"O판정: 평균={np.mean(eval_kl_o):.2f}  중앙값={np.median(eval_kl_o):.2f}")
    print(f"X판정: 평균={np.mean(eval_kl_x):.2f}  중앙값={np.median(eval_kl_x):.2f}")
    print()

    # 임계값 탐색
    print("=== KL_cluster 임계값별 필터 성능 ===")
    print(f"{'threshold':>10} {'precision':>10} {'recall':>8} {'f1':>8} {'tp':>5} {'fp':>5} {'tn':>5} {'fn':>5}")
    print("-" * 60)
    best = None
    for thr in [0, 5, 10, 15, 20, 25, 30, 40, 50]:
        res = evaluate_kl_threshold(results, user_eval, thr)
        marker = " ← best F1" if (best is None or res["f1"] > best["f1"]) else ""
        if best is None or res["f1"] > best["f1"]:
            best = res
        print(f"  {thr:>8}  {res['precision']:>10.3f} {res['recall']:>8.3f} {res['f1']:>8.3f}"
              f" {res['tp']:>5} {res['fp']:>5} {res['tn']:>5} {res['fn']:>5}{marker}")

    print(f"\n최적 임계값: {best['threshold']}  (F1={best['f1']:.3f})")
    print()

    # 임계값 적용 시 실제 필터링 예시
    thr = best["threshold"]
    filtered_x = [r for r in results
                  if user_eval.get(r["canonical"], {}).get("acceptance") == "X"
                  and r["domain_metrics"]["kl_cluster"] < thr]
    kept_o     = [r for r in results
                  if user_eval.get(r["canonical"], {}).get("acceptance") == "O"
                  and r["domain_metrics"]["kl_cluster"] >= thr]

    print(f"=== 임계값 {thr} 적용 시 ===")
    print(f"X 용어 중 필터링됨 ({len(filtered_x)}개):")
    for r in sorted(filtered_x, key=lambda x: x["domain_metrics"]["kl_cluster"])[:10]:
        print(f"  {r['canonical']:<25} kl={r['domain_metrics']['kl_cluster']:.1f}")

    print(f"\nO 용어 중 유지됨 ({len(kept_o)}개 / {len(eval_kl_o)}개):")
    for r in sorted(kept_o, key=lambda x: x["domain_metrics"]["kl_cluster"], reverse=True)[:10]:
        print(f"  {r['canonical']:<25} kl={r['domain_metrics']['kl_cluster']:.1f}")


if __name__ == "__main__":
    main()
