"""把真实研报/财报 PDF 批量入知识库(Week2 2.3)。

替代 seed_corpus 的合成知识:把 `rag/knowledge_base/` 下的 PDF 解析、切块、向量化入 ChromaDB。
doc_id 取文件名(去扩展名)。默认追加;`--reset` 先清空知识库再入。

用法:
    python -m rag.ingest                         # 入 rag/knowledge_base/ 下所有 PDF(追加)
    python -m rag.ingest --reset                 # 先清空知识库,再入上面目录
    python -m rag.ingest a.pdf b.pdf             # 入指定文件
    python -m rag.ingest --reset reports/        # 清空后入某目录

入库后检索器会在下次取用时自动重建(API 层经 refresh_retriever)。
"""
import sys
from pathlib import Path

from .indexer import KnowledgeBase, read_pdf

KB_DIR = Path(__file__).parent / "knowledge_base"


def _pdfs(args: list[str]) -> list[Path]:
    """把命令行参数(文件/目录,或空)展开成 PDF 路径列表。"""
    if not args:
        args = [str(KB_DIR)]
    out = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            out += sorted(p.glob("*.pdf"))
        elif p.suffix.lower() == ".pdf" and p.exists():
            out.append(p)
        else:
            print(f"跳过(非 PDF / 不存在):{a}")
    return out


def ingest(paths: list[Path], reset: bool = False) -> int:
    kb = KnowledgeBase()
    if reset:
        kb.reset()
        print("已清空知识库。")
    total = 0
    for pdf in paths:
        text = read_pdf(pdf)
        if not text.strip():
            print(f"⚠️ 无文本层(可能是扫描件),跳过:{pdf.name}")
            continue
        n = kb.add(pdf.stem, text, meta={"source": "pdf", "file": pdf.name})
        total += n
        print(f"✓ {pdf.name}{n} 块")
    print(f"完成:入库 {total} 块,知识库共 {kb.count()} 块。")
    return total


if __name__ == "__main__":
    args = sys.argv[1:]
    reset = "--reset" in args
    pdfs = _pdfs([a for a in args if a != "--reset"])
    if not pdfs:
        print(f"没有可入库的 PDF。把研报 PDF 放进 {KB_DIR}/ 后重试。")
        sys.exit(1)
    ingest(pdfs, reset=reset)
