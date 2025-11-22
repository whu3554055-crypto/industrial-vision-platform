"""Build FAISS index from markdown knowledge base."""

from __future__ import annotations

import hashlib
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml
from ivp.paths import ensure_dir, get_project_root


def _cache_path(knowledge_dir: Path) -> Path:
    h = hashlib.md5(str(knowledge_dir.resolve()).encode()).hexdigest()[:12]
    return get_project_root() / "data" / "cache" / f"copilot_index_{h}.pkl"


def load_documents(knowledge_dir: Path) -> list[str]:
    docs = []
    for path in sorted(knowledge_dir.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs.append(f"# File: {path.name}\n{text}")
    return docs


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def build_or_load_index(config_path: Path):
    cfg = load_yaml(config_path)
    retr = cfg["retrieval"]
    knowledge_dir = get_project_root() / cfg["paths"]["knowledge_dir"]
    cache = _cache_path(knowledge_dir)

    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)

    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    docs = load_documents(knowledge_dir)
    full_text = "\n\n".join(docs)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=retr["chunk_size"],
        chunk_overlap=retr["chunk_overlap"],
    )
    chunks = splitter.split_text(full_text)

    embeddings = HuggingFaceEmbeddings(model_name=retr["embedding_model"])
    index = FAISS.from_texts(chunks, embeddings)

    ensure_dir(cache.parent)
    with open(cache, "wb") as f:
        pickle.dump((index, chunks), f)

    return index, chunks
