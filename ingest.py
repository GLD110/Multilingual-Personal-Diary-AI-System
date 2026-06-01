from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.faiss import DistanceStrategy
from sentence_transformers import SentenceTransformer

from utils.language import detect_language
from utils.loader import load_txt_files
from utils.splitter import build_splitter


class BgeM3Embeddings(Embeddings):
    """
    Multilingual embeddings wrapper for LangChain, backed by sentence-transformers.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str | None = None,
        normalize_embeddings: bool = True,
        encode_batch_size: int = 16,
        query_prefix: str = "Represent the query for retrieving relevant documents: ",
        document_prefix: str = "Represent the document for retrieval: ",
    ):
        self.model_name = model_name
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self.encode_batch_size = encode_batch_size
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self._model = SentenceTransformer(self.model_name, device=self.device)

    def _embed(self, texts: List[str], *, is_query: bool) -> List[List[float]]:
        if not texts:
            return []
        if is_query:
            texts = [self.query_prefix + t for t in texts]
        else:
            texts = [self.document_prefix + t for t in texts]

        vectors = self._model.encode(
            texts,
            batch_size=self.encode_batch_size,
            show_progress_bar=True,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        # FAISS in LangChain expects plain lists
        return vectors.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts, is_query=False)

    def embed_query(self, text: str) -> List[float]:
        return self._embed([text], is_query=True)[0]


def ingest_diaries(
    *,
    data_dir: str = "data",
    db_dir: str = "db",
    faiss_subdir: str = "faiss",
    model_name: str = "BAAI/bge-m3",
) -> Path:
    """
    Build a multilingual RAG index from local diary text files.
    """
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / data_dir
    db_path = base_dir / db_dir / faiss_subdir
    db_path.mkdir(parents=True, exist_ok=True)

    splitter = build_splitter(chunk_size=500, chunk_overlap=50)
    sources = load_txt_files(data_path)

    documents: List[Document] = []
    for item in sources:
        chunks = splitter.split_text(item.text)
        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            lang = detect_language(chunk)
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "text": chunk,
                        "language": lang,
                        "source": item.source,
                    },
                )
            )

    device = os.environ.get("BGE_DEVICE")  # e.g. "cpu" or "cuda"
    embeddings = BgeM3Embeddings(model_name=model_name, device=device)

    # cosine tends to work best with normalized embedding vectors
    vector_store = FAISS.from_documents(
        documents,
        embeddings,
        distance_strategy=DistanceStrategy.COSINE,
    )
    vector_store.save_local(str(db_path))

    return db_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest diary text files into FAISS (local multilingual RAG).")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--db-dir", default="db")
    parser.add_argument("--faiss-subdir", default="faiss")
    parser.add_argument("--embedding-model", default="BAAI/bge-m3")
    args = parser.parse_args()

    out_dir = ingest_diaries(
        data_dir=args.data_dir,
        db_dir=args.db_dir,
        faiss_subdir=args.faiss_subdir,
        model_name=args.embedding_model,
    )
    print(f"FAISS index saved to: {out_dir}")


if __name__ == "__main__":
    main()

