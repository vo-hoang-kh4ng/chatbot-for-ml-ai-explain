from typing import List, Dict
from pathlib import Path
from pypdf import PdfReader


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    texts = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(texts)


def read_text_like(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_corpus(input_dir: Path) -> List[Dict]:
    docs: List[Dict] = []
    for p in sorted(Path(input_dir).rglob("*")):
        if p.is_dir():
            continue
        if p.suffix.lower() in {".pdf"}:
            text = read_pdf(p)
        elif p.suffix.lower() in {".txt", ".md"}:
            text = read_text_like(p)
        elif p.suffix.lower() in {".json", ".jsonl"}:
            # leave for future structured ingestion
            text = read_text_like(p)
        else:
            continue
        if text.strip():
            docs.append({"id": str(p), "text": text})
    return docs
