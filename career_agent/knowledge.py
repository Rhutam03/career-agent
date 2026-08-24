"""Vector index over the profile documents that back the career agent.

The index is a local ChromaDB collection. Text comes from the LinkedIn PDF and
the hand written summary, embeddings come from OpenAI. Both the MCP retrieval
tool and the research agent read the profile through search() below, so the
answering model never sees the raw documents, only the passages it asked for.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, asdict
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

load_dotenv(override=True)

from career_agent.paths import INDEX_DIR, PROFILE_DIR

COLLECTION_NAME = "profile_documents"
EMBEDDING_MODEL = "text-embedding-3-small"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

_openai: OpenAI | None = None
_store: chromadb.ClientAPI | None = None
_collection = None
_lock = threading.RLock()  # reentrant: collection() calls store() while holding it


@dataclass
class Passage:
    """One retrieved chunk, carrying enough detail to cite it in an answer."""

    id: str
    source: str
    text: str
    distance: float

    def cite(self) -> str:
        return f"[{self.id}] ({self.source})\n{self.text}"

    def as_dict(self) -> dict:
        return asdict(self)


def client() -> OpenAI:
    global _openai
    if _openai is None:
        _openai = OpenAI()
    return _openai


def store() -> chromadb.ClientAPI:
    """One client per process.

    Chroma races on its tenant check when several threads each build their own
    PersistentClient against the same path, which the graph runtime does every
    time it fans its planned queries out across threads.
    """
    global _store
    with _lock:
        if _store is None:
            _store = chromadb.PersistentClient(path=str(INDEX_DIR))
    return _store


def collection():
    global _collection
    with _lock:
        if _collection is None:
            _collection = store().get_or_create_collection(COLLECTION_NAME, embedding_function=None)
    return _collection


def read_sources() -> dict[str, str]:
    """Pull raw text out of every profile document we index."""
    sources: dict[str, str] = {}

    summary = PROFILE_DIR / "summary.txt"
    if summary.exists():
        sources["summary"] = summary.read_text(encoding="utf-8")

    for pdf in sorted(PROFILE_DIR.glob("*.pdf")):
        pages = []
        for page in PdfReader(str(pdf)).pages:
            text = page.extract_text()
            if text:
                pages.append(text)
        if pages:
            sources[pdf.stem] = "\n\n".join(pages)

    if not sources:
        raise FileNotFoundError(f"No profile documents found in {PROFILE_DIR}")
    return sources


def blocks(text: str) -> list[str]:
    """Break text into the smallest units worth keeping together.

    Blank lines first. PDF extraction often produces none at all, so any block
    still larger than a chunk is broken down to its lines.
    """
    units: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        if len(block) <= CHUNK_SIZE:
            units.append(block)
            continue
        units.extend(line.strip() for line in block.split("\n") if line.strip())
    return units


def chunk(text: str) -> list[str]:
    """Pack blocks into overlapping windows of at most CHUNK_SIZE characters.

    Packing rather than slicing keeps a job entry or a skills list whole, which
    matters more for this corpus than an exact token count would.
    """
    chunks: list[str] = []
    current = ""

    for block in blocks(text):
        if len(current) + len(block) + 1 <= CHUNK_SIZE:
            current = f"{current}\n{block}" if current else block
            continue
        if current:
            chunks.append(current)
            tail = current[-CHUNK_OVERLAP:]
            current = f"{tail}\n{block}" if len(tail) + len(block) + 1 <= CHUNK_SIZE else ""
        while len(block) > CHUNK_SIZE:
            chunks.append(block[:CHUNK_SIZE])
            block = block[CHUNK_SIZE - CHUNK_OVERLAP :]
        current = f"{current}\n{block}" if current else block

    if current:
        chunks.append(current)
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    response = client().embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def build_index(force: bool = False) -> int:
    """Chunk, embed and store every profile document. Returns the chunk count."""
    if force:
        global _collection
        try:
            store().delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        with _lock:
            _collection = None
    index = collection()
    if index.count():
        return index.count()

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []

    for source, text in read_sources().items():
        for position, piece in enumerate(chunk(text)):
            ids.append(f"{source}-{position:03d}")
            documents.append(piece)
            metadatas.append({"source": source, "position": position})

    for start in range(0, len(documents), 64):
        window = slice(start, start + 64)
        index.add(
            ids=ids[window],
            documents=documents[window],
            metadatas=metadatas[window],
            embeddings=embed(documents[window]),
        )
    return len(documents)


def ensure_index() -> int:
    return collection().count() or build_index()


def search(query: str, k: int = 4) -> list[Passage]:
    """Return the k passages closest to the query."""
    ensure_index()
    results = collection().query(
        query_embeddings=embed([query]),
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    passages: list[Passage] = []
    for chunk_id, document, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        passages.append(
            Passage(
                id=chunk_id,
                source=str(metadata.get("source", "unknown")),
                text=document,
                distance=float(distance),
            )
        )
    return passages


if __name__ == "__main__":
    print(f"Indexed {build_index(force=True)} chunks into {INDEX_DIR}")
    for passage in search("what machine learning projects has he shipped?"):
        print(f"\n{passage.distance:.3f} {passage.cite()[:300]}")
