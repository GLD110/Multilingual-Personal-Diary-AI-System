from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, List

from llama_cpp import Llama
from langchain_community.vectorstores import FAISS

from utils.language import detect_language
from utils.prompts import build_prompt
from ingest import BgeM3Embeddings


def _load_faiss(
    *,
    db_dir: str = "db",
    faiss_subdir: str = "faiss",
    embedding_model_name: str = "BAAI/bge-m3",
) -> FAISS:
    base_dir = Path(__file__).resolve().parent
    db_path = base_dir / db_dir / faiss_subdir
    device = os.environ.get("BGE_DEVICE")
    embeddings = BgeM3Embeddings(model_name=embedding_model_name, device=device)

    return FAISS.load_local(str(db_path), embeddings, allow_dangerous_deserialization=True)


def _load_llm(*, model_path: str) -> Llama:
    # These env vars let you tune generation without editing code.
    n_ctx = int(os.environ.get("LLM_N_CTX", "4096"))
    n_threads = int(os.environ.get("LLM_N_THREADS", str(max(1, os.cpu_count() or 1))))
    n_batch = int(os.environ.get("LLM_N_BATCH", "64"))
    n_gpu_layers = int(os.environ.get("LLM_N_GPU_LAYERS", "0"))

    return Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_threads=n_threads,
        n_batch=n_batch,
        n_gpu_layers=n_gpu_layers,
        verbose=False,
    )


def answer_question(
    question: str,
    *,
    top_k: int = 5,
    db_dir: str = "db",
    faiss_subdir: str = "faiss",
    embedding_model_name: str = "BAAI/bge-m3",
    gguf_path: str = "models/llm.gguf",
) -> Dict[str, Any]:
    base_dir = Path(__file__).resolve().parent
    model_path = base_dir / gguf_path

    detected_language = detect_language(question)

    vector_store = _load_faiss(
        db_dir=db_dir,
        faiss_subdir=faiss_subdir,
        embedding_model_name=embedding_model_name,
    )

    # similarity_search_with_score gives (Document, score).
    # With cosine distance, score meaning depends on internal conversion,
    # but ordering is what we care about.
    results = vector_store.similarity_search_with_score(question, k=top_k)

    retrieved_chunks: List[Dict[str, Any]] = []
    for doc, score in results:
        retrieved_chunks.append(
            {
                "text": doc.metadata.get("text", doc.page_content),
                "language": doc.metadata.get("language"),
                "source": doc.metadata.get("source"),
                "score": float(score),
            }
        )

    context_blocks: List[str] = []
    for idx, ch in enumerate(retrieved_chunks, start=1):
        lang = ch.get("language") or "unknown"
        source = ch.get("source") or "unknown"
        context_blocks.append(f"[{idx}] ({lang}, {source}):\n{ch['text']}")
    context = "\n\n".join(context_blocks)

    prompt = build_prompt(
        instruction_language=detected_language,
        context=context,
        question=question,
    )

    llm = _load_llm(model_path=str(model_path))

    max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "512"))
    temperature = float(os.environ.get("LLM_TEMPERATURE", "0.2"))
    top_p = float(os.environ.get("LLM_TOP_P", "0.95"))

    # llama-cpp-python returns a dict-like completion.
    out = llm(
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    answer_text = out["choices"][0]["text"].strip() if isinstance(out, dict) else str(out).strip()

    return {
        "answer": answer_text,
        "retrieved_chunks": retrieved_chunks,
        "detected_language": detected_language,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the local multilingual diary RAG index.")
    parser.add_argument("question", type=str, help="Question in any supported language.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--db-dir", default="db")
    parser.add_argument("--faiss-subdir", default="faiss")
    parser.add_argument("--embedding-model", default="BAAI/bge-m3")
    parser.add_argument("--gguf-path", default="models/llm.gguf")
    args = parser.parse_args()

    res = answer_question(
        args.question,
        top_k=args.top_k,
        db_dir=args.db_dir,
        faiss_subdir=args.faiss_subdir,
        embedding_model_name=args.embedding_model,
        gguf_path=args.gguf_path,
    )

    print("\nDetected language:", res["detected_language"])
    print("\nAnswer:\n" + res["answer"])
    print("\nRetrieved chunks:")
    for i, ch in enumerate(res["retrieved_chunks"], start=1):
        print(f"\nChunk {i} | score={ch['score']:.4f} | {ch.get('language')} | {ch.get('source')}")
        print(ch["text"])


if __name__ == "__main__":
    main()

