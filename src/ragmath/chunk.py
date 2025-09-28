from typing import List, Dict
import re
import nltk

_tokenizer = nltk.data.load("tokenizers/punkt/english.pickle")


def split_by_headings(text: str) -> List[str]:
    # Simple markdown-like heading split
    parts = re.split(r"\n\s*(?:#{1,6}\s+|\d+\.\s+)", text)
    parts = [p.strip() for p in parts if p and p.strip()]
    return parts if parts else [text]


def sentence_tokenize(text: str) -> List[str]:
    try:
        return _tokenizer.tokenize(text)
    except Exception:
        return re.split(r"(?<=[.!?])\s+", text)


def chunk_text(text: str, target_tokens: int = 256, overlap_tokens: int = 64, use_headings_split: bool = True) -> List[Dict]:
    # naive tokenization by whitespace count as proxy
    def token_len(s: str) -> int:
        return max(1, len(s.split()))

    blocks = split_by_headings(text) if use_headings_split else [text]
    chunks: List[Dict] = []
    for b in blocks:
        sentences = sentence_tokenize(b)
        cur, cur_len = [], 0
        for s in sentences:
            s_len = token_len(s)
            if cur_len + s_len > target_tokens and cur:
                chunk_text_str = " ".join(cur).strip()
                chunks.append({"text": chunk_text_str})
                # overlap by last N tokens
                overlap = " ".join(chunk_text_str.split()[-overlap_tokens:]) if overlap_tokens > 0 else ""
                cur, cur_len = ([overlap] if overlap else []), token_len(overlap)
            cur.append(s)
            cur_len += s_len
        if cur:
            chunks.append({"text": " ".join(cur).strip()})
    return chunks
