# 知识库 PDF 目录

把研报 / 财报 PDF 放进本目录,然后批量入库:

```bash
.venv/bin/python -m rag.ingest            # 入本目录所有 PDF(追加)
.venv/bin/python -m rag.ingest --reset    # 先清空知识库再入(替代种子语料)
```

- `doc_id` 取文件名(去 `.pdf`)。
- 仅支持带文本层的 PDF;扫描件(纯图片)需 OCR,暂不支持。
- PDF 本身不进 git(见 `.gitignore`),仅保留本目录与说明。
- 未入任何 PDF 时,RAG 仍可用 `rag/seed_corpus.py` 的种子知识跑通(`build_seed_kb()`)。
