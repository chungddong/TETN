"""
0단계: 전처리
- Unicode NFKC 정규화
- Kiwi 형태소 분석
- 문장 분리
- 결과 jsonlines 저장
"""
import json
import unicodedata
from pathlib import Path
import jsonlines
import yaml
from kiwipiepy import Kiwi
import time
from tqdm import tqdm


def load_config(config_path="config.yaml"):
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip()


def load_corpus_files(corpus_dir: str, subfolders: list[str] | None = None) -> list[Path]:
    """말뭉치 디렉토리에서 JSON 파일 목록 반환."""
    base = Path(corpus_dir)
    if subfolders:
        files = []
        for sf in subfolders:
            files.extend((base / sf).glob("*.json"))
    else:
        files = []
        for folder in base.iterdir():
            if folder.is_dir():
                files.extend(folder.glob("*.json"))
    return sorted(files)


def parse_json_file(path: Path) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def preprocess(config_path: str = "config.yaml", subfolders: list[str] | None = None):
    cfg = load_config(config_path)
    corpus_dir = cfg["data"]["corpus_dir"]
    out_dir = Path(cfg["data"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    min_len = cfg["preprocess"]["min_text_length"]

    kiwi = Kiwi()

    files = load_corpus_files(corpus_dir, subfolders)
    total = len(files)
    print(f"총 파일 수: {total:,}")
    print(f"출력 경로: {out_dir / 'corpus.jsonl'}\n")

    out_path = out_dir / "corpus.jsonl"
    start = time.time()
    count = 0
    skip = 0

    bar_fmt = "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
    with jsonlines.open(out_path, mode="w") as writer, \
         tqdm(total=total, desc="전처리", unit="파일",
              bar_format=bar_fmt, dynamic_ncols=True) as pbar:

        for path in files:
            raw = parse_json_file(path)
            if raw is None:
                skip += 1
                pbar.update(1)
                continue

            meta = raw.get("metadata", {})
            ko_info = raw.get("corpus", {}).get("ko_info", [])

            for seg in ko_info:
                text = seg.get("ko_txt", "")
                if not text:
                    continue
                text = normalize(text)
                if len(text) < min_len:
                    continue

                sentences = [s.text for s in kiwi.split_into_sents(text)]
                morphs = []
                for sent in sentences:
                    tokens = kiwi.tokenize(sent)
                    morphs.append([
                        {"form": t.form, "tag": t.tag, "start": t.start, "len": t.len}
                        for t in tokens
                    ])

                terms = [t.strip() for t in meta.get("terminology", "").split(",") if t.strip()]

                writer.write({
                    "id": path.stem,
                    "category": meta.get("category", ""),
                    "sub_category": meta.get("sub_category", ""),
                    "text": text,
                    "sentences": sentences,
                    "morphs": morphs,
                    "gold_terms": terms,
                })
                count += 1

            pbar.set_postfix(저장=f"{count:,}", 스킵=skip, refresh=False)
            pbar.update(1)

    elapsed = time.time() - start
    print(f"\n완료: {count:,}건 저장 → {out_path}")
    print(f"스킵(파싱 오류): {skip}건")
    print(f"총 소요 시간: {elapsed:.1f}s  ({elapsed/max(count,1)*1000:.0f}ms/건)")


if __name__ == "__main__":
    import sys
    # 특정 subfolder만 처리하려면 인자로 전달 가능
    # 예: python preprocess.py TL_웹저널_농림축산_가축업
    subfolders = sys.argv[1:] if len(sys.argv) > 1 else None
    preprocess(subfolders=subfolders)
