# Chatbot RAG Giải thích Công thức & Định lý Toán học

Một hệ thống RAG tối giản nhưng runnable để truy hồi ngữ cảnh từ giáo trình/transcripts và tạo lời giải thích sư phạm cho các khái niệm toán học nền tảng AI/ML.

## Kiến trúc
- Ingestion: trích xuất text cơ bản từ PDF và transcripts, chunking theo ngữ nghĩa.
- Embeddings: hỗ trợ `all-MiniLM-L6-v2` (mặc định) và tùy chọn `BAAI/bge-m3` nếu môi trường cho phép.
- Vector store: FAISS (L2/IP) với metadata.
- Generator: Flan-T5 (mặc định: `google/flan-t5-base`) dùng prompt sư phạm.
- CLI: `rag-cli` để ingest/index/ask.

## Cài đặt
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m nltk.downloader punkt
# CÀI ĐẶT PACKAGE Ở CHẾ ĐỘ EDITABLE (khuyến nghị để dùng CLI/module)
pip install -e .
```

## Cấu trúc thư mục
```
src/
  ragmath/
    __init__.py
    config.py
    ingest.py
    chunk.py
    embed.py
    vectorstore_faiss.py
    retriever.py
    generator.py
    pipeline.py
    cli.py
 data/
   raw/        # để PDF/transcripts
   processed/
 index/
 eval/
   r_eval.py
   g_eval_rubric.json
```

## Ví dụ sử dụng
```bash
# 1) Đặt tài liệu vào data/raw/
# 2) Tạo chỉ mục
rag-cli ingest --input data/raw --index index --model all-MiniLM-L6-v2

# 3) Hỏi
rag-cli ask --index index \
  --question "Giải thích vai trò của eigenvalues trong PCA với ví dụ" \
  --generator google/flan-t5-base --topk 3
```

Gợi ý: Nếu bạn muốn chạy dưới dạng module, đảm bảo package đã được cài bằng `pip install -e .`, sau đó lệnh `python -m ragmath.cli ...` cũng sẽ hoạt động.

## Lưu ý
- Để dùng `BAAI/bge-m3`, bạn cần đủ RAM/VRAM. Nếu gặp lỗi tải model, dùng `all-MiniLM-L6-v2`.
- PDF parsing ở đây là baseline (pypdf). Để bảo toàn công thức LaTeX/MathML, xem phần MinerU/OCR math trong luận văn và bổ sung pipeline riêng.
