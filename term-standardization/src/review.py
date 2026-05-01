"""
5단계: 검토 인터페이스
- draft_glossary.jsonl → Excel 검토 파일 생성
- 검토 완료된 Excel → final_glossary.jsonl 변환

사용법:
  # 1) 검토 Excel 생성
  python src/review.py export

  # 2) Excel에서 검토 후 (action 컬럼: accept / reject / edit)
  #    edit 시 canonical_edited, definition_edited 컬럼 수정

  # 3) 검토 결과 → final_glossary.jsonl 변환
  python src/review.py import
"""

import sys
import json
from pathlib import Path
import jsonlines
import yaml
import pandas as pd


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def export_to_excel(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    out_dir = Path(cfg["data"]["output_dir"])

    in_path  = out_dir / "draft_glossary.jsonl"
    out_path = out_dir / "review.xlsx"

    with jsonlines.open(in_path) as r:
        entries = list(r)

    rows = []
    for e in entries:
        rows.append({
            "action":            "accept",          # accept / reject / edit
            "cluster_id":        e["cluster_id"],
            "canonical":         e["canonical"],
            "canonical_edited":  "",                # edit 시 여기에 수정
            "variants":          " | ".join(e.get("variants", [])),
            "definition":        e.get("definition", ""),
            "definition_edited": "",                # edit 시 여기에 수정
            "is_domain_term":    e.get("is_domain_term", True),
            "confidence":        e.get("confidence", 0.9),
            "source_canonical":  e.get("source_canonical", ""),
            "source_cvalue":     e.get("source_cvalue", 0),
            "source_freq":       e.get("source_freq", 0),
            "in_gold":           e.get("in_gold", False),
            "is_unigram":        e.get("is_unigram", False),
            "used_model":        e.get("used_model", ""),
        })

    df = pd.DataFrame(rows)

    # confidence 오름차순 정렬 (낮은 것 먼저 검토)
    df = df.sort_values(["confidence", "source_cvalue"], ascending=[True, False])

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="검토")

        ws = writer.sheets["검토"]

        # 컬럼 너비 설정
        col_widths = {
            "A": 10,  # action
            "B": 10,  # cluster_id
            "C": 25,  # canonical
            "D": 25,  # canonical_edited
            "E": 50,  # variants
            "F": 60,  # definition
            "G": 60,  # definition_edited
            "H": 12,  # is_domain_term
            "I": 10,  # confidence
            "J": 25,  # source_canonical
            "K": 12,  # source_cvalue
            "L": 10,  # source_freq
            "M": 8,   # in_gold
            "N": 8,   # is_unigram
            "O": 15,  # used_model
        }
        for col, width in col_widths.items():
            ws.column_dimensions[col].width = width

        # action 컬럼 드롭다운 (데이터 유효성)
        from openpyxl.worksheet.datavalidation import DataValidation
        dv = DataValidation(
            type="list",
            formula1='"accept,reject,edit"',
            allow_blank=False,
        )
        ws.add_data_validation(dv)
        dv.sqref = f"A2:A{len(df)+1}"

        # confidence 낮은 행 색상 표시
        from openpyxl.styles import PatternFill
        yellow = PatternFill(start_color="FFFF99", end_color="FFFF99", fill_type="solid")
        orange = PatternFill(start_color="FFCC99", end_color="FFCC99", fill_type="solid")

        for row_idx, (_, row) in enumerate(df.iterrows(), start=2):
            conf = row["confidence"]
            if conf < 0.7:
                fill = orange
            elif conf < 0.9:
                fill = yellow
            else:
                fill = None

            if fill:
                for col_idx in range(1, 16):
                    ws.cell(row=row_idx, column=col_idx).fill = fill

        # 헤더 고정
        ws.freeze_panes = "A2"

    print(f"완료: {len(df):,}개 엔트리 → {out_path}")
    print(f"\n검토 방법:")
    print(f"  1. {out_path} 열기")
    print(f"  2. action 컬럼: accept(유지) / reject(제외) / edit(수정)")
    print(f"  3. edit 선택 시 canonical_edited 또는 definition_edited 컬럼에 수정 내용 입력")
    print(f"  4. 저장 후: python src/review.py import")


def import_from_excel(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    out_dir = Path(cfg["data"]["output_dir"])

    in_path  = out_dir / "review.xlsx"
    out_path = out_dir / "final_glossary.jsonl"

    df = pd.read_excel(in_path, sheet_name="검토")
    df = df.fillna("")

    accepted = 0
    rejected = 0
    edited   = 0
    errors   = 0

    with jsonlines.open(out_path, mode="w") as writer:
        for _, row in df.iterrows():
            action = str(row.get("action", "accept")).strip().lower()

            if action == "reject":
                rejected += 1
                continue

            try:
                canonical = (
                    str(row["canonical_edited"]).strip()
                    if str(row.get("canonical_edited", "")).strip()
                    else str(row["canonical"]).strip()
                )
                definition = (
                    str(row["definition_edited"]).strip()
                    if str(row.get("definition_edited", "")).strip()
                    else str(row["definition"]).strip()
                )
                variants_raw = str(row.get("variants", "")).strip()
                variants = [v.strip() for v in variants_raw.split("|") if v.strip()]

                entry = {
                    "canonical":      canonical,
                    "variants":       variants,
                    "definition":     definition if definition else None,
                    "is_domain_term": bool(row.get("is_domain_term", True)),
                    "confidence":     float(row.get("confidence", 0.9)),
                    "cluster_id":     int(row.get("cluster_id", -1)),
                    "source_cvalue":  float(row.get("source_cvalue", 0)),
                    "source_freq":    int(row.get("source_freq", 0)),
                    "in_gold":        bool(row.get("in_gold", False)),
                    "reviewed":       True,
                    "action":         action,
                }
                writer.write(entry)

                if action == "edit":
                    edited += 1
                else:
                    accepted += 1

            except Exception as ex:
                errors += 1
                print(f"  오류 (행 {_ + 2}): {ex}")

    total = accepted + edited
    print(f"\n완료: {total:,}개 최종 엔트리 → {out_path}")
    print(f"  accept: {accepted:,}개")
    print(f"  edit:   {edited:,}개")
    print(f"  reject: {rejected:,}개")
    print(f"  오류:   {errors:,}개")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "export"

    if cmd == "export":
        export_to_excel()
    elif cmd == "import":
        import_from_excel()
    else:
        print("사용법: python src/review.py [export|import]")
