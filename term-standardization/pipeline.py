"""
전체 파이프라인 실행 스크립트
0단계: 전처리              (src/preprocess.py)
1단계: 용어 추출           (src/extract.py)
2단계: 변형 탐지           (src/variant.py)
3단계: 의미 클러스터링      (src/cluster.py)
4단계: 사전 생성           (src/generate.py)
5단계: 도메인 특화 점수     (src/domain_specificity.py)
6단계: Weirdness 계산      (src/domain_filter_A.py)
7단계: 최종 필터링         (자동 — quality_score+Weirdness+KL 앙상블)

사용법:
  python pipeline.py                  # 전체 실행
  python pipeline.py --from 2         # 2단계부터 재실행
  python pipeline.py --only 5         # 특정 단계만 실행
  python pipeline.py --dry-run        # 실행 계획만 출력
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


STEPS = [
    {"id": 0, "name": "전처리",              "script": "src/preprocess.py",        "args": ["TL_웹저널_농림축산_가축업"]},
    {"id": 1, "name": "용어 추출",            "script": "src/extract.py",            "args": []},
    {"id": 2, "name": "변형 탐지",            "script": "src/variant.py",            "args": []},
    {"id": 3, "name": "의미 클러스터링",       "script": "src/cluster.py",            "args": []},
    {"id": 4, "name": "사전 생성",            "script": "src/generate.py",           "args": ["--no-unigrams"]},
    {"id": 5, "name": "도메인 특화 점수",      "script": "src/domain_specificity.py", "args": []},
    {"id": 6, "name": "Weirdness+앙상블",     "script": "src/domain_filter_A.py",    "args": []},
    {"id": 7, "name": "최종 필터링",          "script": "src/finalize.py",           "args": []},
]

PYTHON = sys.executable


def run_step(step: dict, dry_run: bool = False) -> bool:
    cmd = [PYTHON, step["script"]] + step["args"]
    print(f"\n{'='*60}")
    print(f"[{step['id']}단계] {step['name']}")
    print(f"  명령: {' '.join(cmd)}")
    print(f"{'='*60}")

    if dry_run:
        print("  (dry-run: 실행 건너뜀)")
        return True

    start = time.time()
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    elapsed = time.time() - start

    if result.returncode == 0:
        print(f"\n  ✓ 완료 ({elapsed:.1f}s)")
        return True
    else:
        print(f"\n  ✗ 실패 (exit code {result.returncode})")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from",  type=int, default=0,    dest="from_step", help="시작 단계 (0~4)")
    parser.add_argument("--only",  type=int, default=None,                   help="특정 단계만 실행")
    parser.add_argument("--dry-run", action="store_true",                    help="실행 계획만 출력")
    args = parser.parse_args()

    if args.only is not None:
        steps_to_run = [s for s in STEPS if s["id"] == args.only]
    else:
        steps_to_run = [s for s in STEPS if s["id"] >= args.from_step]

    print("실행 계획:")
    for s in steps_to_run:
        print(f"  [{s['id']}] {s['name']}")

    total_start = time.time()
    for step in steps_to_run:
        success = run_step(step, dry_run=args.dry_run)
        if not success:
            print(f"\n파이프라인 중단: {step['name']} 실패")
            sys.exit(1)

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"파이프라인 완료 (총 {total_elapsed:.1f}s)")


if __name__ == "__main__":
    main()
