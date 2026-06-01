# Multilingual Personal Diary AI System (Local RAG)

This project builds a fully local Retrieval-Augmented Generation (RAG) system for personal diary text.
It supports **Chinese (zh)**, **Japanese (ja)**, **Korean (ko)**, **Russian (ru)**, and **English (en)**.

## What it does

1. Loads UTF-8 `.txt` diaries from `data/`
2. Splits diary text into CJK-friendly chunks (no whitespace dependency)
3. Detects the language for each chunk with `langdetect` + script heuristics
4. Embeds chunks with **`BAAI/bge-m3`**
5. Stores vectors in a local **FAISS** index in `db/`
6. Lets you ask questions in any supported language
7. Retrieves relevant chunks cross-language and answers in the **same language as your question**

## Offline / privacy note

There are **no external APIs** used at runtime.  
You must have the embedding model (`BAAI/bge-m3`) and your GGUF model (`models/llm.gguf`) available locally.
The first time you install, you may need network access to download model weights; afterwards, reruns are offline.

## Folder layout

- `data/*.txt`: your diary files (must be UTF-8)
- `models/llm.gguf`: your local GGUF LLM (must support multilingual output)
- `db/`: FAISS index saved here by ingestion
- `utils/`: language detection, loader, splitter, prompts

## Setup

From the `diary-ai/` directory:

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

If you are using PowerShell, you can also use:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Make sure you have:

- Your embedding model cached (via `sentence-transformers`)
- Your LLM GGUF at `models/llm.gguf`

### Windows note: `llama-cpp-python` installation

`llama-cpp-python` sometimes requires C/C++ build tools when a prebuilt wheel isn't available for your environment.
If `cl` / `nmake` are missing, pip will try (and fail) to compile.

Check:

```powershell
where cl
where nmake
```

If these are missing, install "Desktop development with C++" in **Visual Studio Build Tools** and rerun:

```powershell
pip install -r requirements.txt
```

#### Manual wheel install (no C++ compiler)

If you don’t want to install Visual Studio Build Tools, you can install a prebuilt wheel directly.
For your setup (Python 3.10 x64), use:

- `llama_cpp_python-0.3.19-cp310-cp310-win_amd64.whl`
- Wheel URL:
  `https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.19/llama_cpp_python-0.3.19-cp310-cp310-win_amd64.whl`

From the `diary-ai/` folder (PowerShell):

```powershell
Invoke-WebRequest -Uri "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.19/llama_cpp_python-0.3.19-cp310-cp310-win_amd64.whl" -OutFile "llama_cpp_python-0.3.19-cp310-cp310-win_amd64.whl"
python -m pip install .\llama_cpp_python-0.3.19-cp310-cp310-win_amd64.whl
pip install -r requirements.txt
```

## Add diary files

Place UTF-8 diary files here:

`diary-ai/data/your_diary.txt`

Mixed-language files are allowed; chunk-level detection handles it.

## Run

Build the index (if needed) and start the CLI:

```bash
python main.py
```

To force rebuild:

```bash
python main.py --ingest
```

## Multilingual usage examples

After the system starts, type questions like:

```text
What did I write about travel yesterday?
```

```text
请根据以下日记内容回答问题：我今天感觉如何？
```

```text
次の内容に基づいて、私の気持ちを教えてください。
```

```text
내가 오늘 무슨 생각을 했는지 설명해줘.
```

```text
Какое у меня было настроение сегодня?
```

The CLI will print:

- Detected language
- Answer
- Retrieved chunks (with source + language)

## Tuning (optional)

You can control generation without editing code using environment variables:

- `LLM_N_CTX` (default: `4096`)
- `LLM_MAX_TOKENS` (default: `512`)
- `LLM_TEMPERATURE` (default: `0.2`)
- `LLM_TOP_P` (default: `0.95`)
- `LLM_N_GPU_LAYERS` (default: `0`)
- `BGE_DEVICE` (default: SentenceTransformer auto)

