# -*- coding: utf-8 -*-
"""
RAG 文档加载、分块与向量库构建/加载。
支持 data 目录下的 .txt、.pdf、.docx 文件。
依赖: pip install sentence-transformers pymupdf python-docx

离线模式：在调用前设置 os.environ["HF_HUB_OFFLINE"]="1" 可强制使用本地模型。
"""

import os

# 若主脚本已设置，此处确保离线（避免 build_vector_db 单独调用时联网）
if "HF_HUB_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
import re
import json
import pickle
from pathlib import Path
from typing import List, Tuple, Optional


# 文档扩展名
DATA_EXT = (".txt", ".pdf", ".docx")
VECTOR_DB_DIR = "vector_db"
CHUNKS_FILE = "chunks.pkl"
EMBEDDINGS_FILE = "embeddings.npy"
META_FILE = "meta.json"


def _read_txt(path: str) -> str:
    for enc in ("utf-8", "gbk", "gb2312"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    raise ValueError(f"无法解码文本文件: {path}")


def _read_pdf(path: str) -> str:
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("请安装 PyMuPDF: pip install pymupdf")
    text_list = []
    doc = fitz.open(path)
    for page in doc:
        text_list.append(page.get_text())
    doc.close()
    return "\n".join(text_list).strip()


def _read_docx(path: str) -> str:
    try:
        from docx import Document
    except ImportError:
        raise ImportError("请安装 python-docx: pip install python-docx")
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()


def load_text_from_file(path: str) -> str:
    """从单个文件加载纯文本。支持 .txt / .pdf / .docx。"""
    path = os.path.abspath(path)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        return _read_txt(path)
    if ext == ".pdf":
        return _read_pdf(path)
    if ext == ".docx":
        return _read_docx(path)
    raise ValueError(f"不支持的文件类型: {ext}，仅支持 {DATA_EXT}")


def load_all_documents(data_dir: str) -> List[Tuple[str, str]]:
    """
    扫描 data_dir 下所有 .txt/.pdf/.docx，返回 [(文件名, 全文), ...]。
    """
    data_dir = os.path.abspath(data_dir)
    if not os.path.isdir(data_dir):
        return []
    result = []
    for name in sorted(os.listdir(data_dir)):
        if name.startswith("."):
            continue
        path = os.path.join(data_dir, name)
        if not os.path.isfile(path):
            continue
        ext = os.path.splitext(name)[1].lower()
        if ext not in DATA_EXT:
            continue
        try:
            text = load_text_from_file(path)
            text = re.sub(r"\s+", " ", text).strip()
            if text:
                result.append((name, text))
        except Exception as e:
            print(f"  跳过 {name}: {e}")
    return result


def chunk_text(
    text: str,
    chunk_size: int = 400,
    overlap: int = 80,
    separators: Optional[List[str]] = None,
) -> List[str]:
    """
    按长度分块，尽量在分隔符处切分。overlap 为块间重叠字符数。
    """
    if not 0 <= overlap < chunk_size:
        raise ValueError("require 0 <= overlap < chunk_size")
    separators = separators or ["\n", "。", "！", "？", ".", " "]
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            candidates = [(text.rfind(sep, start + overlap + 1, end), len(sep))
                          for sep in separators if sep]
            pos, width = max(candidates, default=(-1, 0))
            if pos >= 0:
                end = pos + width
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks


def build_chunks_from_data_dir(
    data_dir: str,
    chunk_size: int = 400,
    overlap: int = 80,
) -> List[Tuple[str, str]]:
    """
    从 data 目录加载所有文档并分块，返回 [(来源文件名, 块文本), ...]。
    """
    docs = load_all_documents(data_dir)
    all_chunks = []
    for name, text in docs:
        for c in chunk_text(text, chunk_size=chunk_size, overlap=overlap):
            all_chunks.append((name, c))
    return all_chunks


def build_vector_db(
    data_dir: str,
    vector_db_dir: str,
    embed_model_name: str = "BAAI/bge-small-zh-v1.5",
    chunk_size: int = 400,
    overlap: int = 80,
    use_fp16: bool = True,
) -> Tuple[List[Tuple[str, str]], "np.ndarray"]:
    """
    将 data_dir 下文档分块、向量化并保存到 vector_db_dir。
    返回 (chunks_with_source, embeddings)。
    """
    import numpy as np
    from sentence_transformers import SentenceTransformer

    chunks_with_source = build_chunks_from_data_dir(data_dir, chunk_size=chunk_size, overlap=overlap)
    if not chunks_with_source:
        raise FileNotFoundError(f"在 {data_dir} 下未找到 .txt/.pdf/.docx 文件，或全部解析失败。")

    texts = [c[1] for c in chunks_with_source]
    model = SentenceTransformer(embed_model_name)
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    os.makedirs(vector_db_dir, exist_ok=True)
    with open(os.path.join(vector_db_dir, CHUNKS_FILE), "wb") as f:
        pickle.dump(chunks_with_source, f, protocol=pickle.HIGHEST_PROTOCOL)
    np.save(os.path.join(vector_db_dir, EMBEDDINGS_FILE), embeddings)
    meta = {
        "embed_model": embed_model_name,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "num_chunks": len(chunks_with_source),
    }
    with open(os.path.join(vector_db_dir, META_FILE), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return chunks_with_source, embeddings


def load_vector_db(vector_db_dir: str) -> Tuple[List[Tuple[str, str]], "np.ndarray", dict]:
    """
    从 vector_db_dir 加载分块与向量。返回 (chunks_with_source, embeddings, meta)。
    """
    import numpy as np

    path_chunks = os.path.join(vector_db_dir, CHUNKS_FILE)
    path_emb = os.path.join(vector_db_dir, EMBEDDINGS_FILE)
    path_meta = os.path.join(vector_db_dir, META_FILE)
    if not all(os.path.isfile(p) for p in (path_chunks, path_emb)):
        raise FileNotFoundError(f"向量库不存在或未构建，请先运行 --build: {vector_db_dir}")

    with open(path_chunks, "rb") as f:
        chunks_with_source = pickle.load(f)
    embeddings = np.load(path_emb)
    meta = {}
    if os.path.isfile(path_meta):
        with open(path_meta, "r", encoding="utf-8") as f:
            meta = json.load(f)
    return chunks_with_source, embeddings, meta

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build the local retrieval index")
    parser.add_argument("documents")
    parser.add_argument("--out", default="vector_db")
    parser.add_argument("--model", default=os.getenv("BGE_EMBED_MODEL", "./mod/bge-small-zh-v1.5"))
    args = parser.parse_args()
    build_vector_db(args.documents, args.out, args.model)
