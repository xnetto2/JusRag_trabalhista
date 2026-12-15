from __future__ import annotations

import argparse
import json
import math
import os
import re
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from rag_common import DOCUMENTS, INDEX_DIR, load_json, read_parquet, tokenize

SYSTEM_PROMPT = ("Responda somente com base no contexto. Cite tipo e número do enunciado. "
    "Se o contexto não bastar, declare isso.")
QWEN_GGUF = Path(os.environ.get("QWEN_GGUF_PATH",
    r"C:\LLMs\Qwen\Qwen3-4B-GGUF\Qwen3-4B-Q4_K_M.gguf"))


def bm25_scores(query: str, index: dict) -> np.ndarray:
    scores = np.zeros(len(index["tokens"]), dtype=np.float32)
    qterms = set(tokenize(query))
    for i, tokens in enumerate(index["tokens"]):
        tf = Counter(tokens)
        dl = index["lengths"][i]
        for term in qterms:
            freq = tf.get(term, 0)
            if not freq:
                continue
            denom = freq + index["k1"] * (1 - index["b"] + index["b"] * dl / index["avgdl"])
            scores[i] += index["idf"].get(term, 0.0) * freq * (index["k1"] + 1) / denom
    return scores


def rrf(*rankings: np.ndarray, k: int = 60) -> np.ndarray:
    result = np.zeros(len(rankings[0]), dtype=np.float32)
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            result[idx] += 1.0 / (k + rank)
    return result


def anthropic_generate(prompt: str, model: str) -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("Defina ANTHROPIC_API_KEY para usar --generate.")
    body = json.dumps({
        "model": model,
        "max_tokens": 1024,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    request = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, method="POST",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = json.load(response)
    return "\n".join(x["text"] for x in data["content"] if x["type"] == "text")


def qwen_generate(prompt: str, model_path: Path) -> str:
    if not model_path.exists():
        raise SystemExit(f"Modelo GGUF não encontrado em {model_path}. "
            "Ajuste --qwen-path ou a variável QWEN_GGUF_PATH.")
    try:
        from llama_cpp import Llama
    except ImportError:
        raise SystemExit("Instale llama-cpp-python para a geração local: "
            "pip install llama-cpp-python")
    llm = Llama(model_path=str(model_path), n_ctx=8192, n_gpu_layers=-1, verbose=False)
    result = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT + " /no_think"},
            {"role": "user", "content": prompt},
        ],
        max_tokens=1024, temperature=0.2)
    text = result["choices"][0]["message"]["content"]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Consulta o corpus por BM25, vetor ou modo híbrido.")
    parser.add_argument("pergunta")
    parser.add_argument("--mode", choices=("bm25", "vector", "hybrid"), default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--documents", type=Path, default=DOCUMENTS)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--backend", choices=("local", "anthropic"), default="local",
        help="Geração: 'local' (Qwen3-4B via llama.cpp, padrão) ou 'anthropic' (API).")
    parser.add_argument("--qwen-path", type=Path, default=QWEN_GGUF,
        help="Caminho do .gguf do Qwen3-4B (padrão: QWEN_GGUF_PATH ou C:\\LLMs\\...).")
    parser.add_argument("--anthropic-model", default="claude-haiku-4-5")
    args = parser.parse_args()
    rows = read_parquet(args.documents)
    bm25 = load_json(args.index_dir / "bm25.json")
    lexical = bm25_scores(args.pergunta, bm25)
    lexical_rank = np.argsort(-lexical)

    if args.mode != "bm25":
        vector_config = load_json(args.index_dir / "vector_config.json")
        embeddings = np.load(args.index_dir / "embeddings.npy")
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(vector_config["model"])
        query_vector = model.encode([args.pergunta], normalize_embeddings=True)[0]
        semantic = embeddings @ query_vector
        semantic_rank = np.argsort(-semantic)
    if args.mode == "bm25":
        scores, ranking = lexical, lexical_rank
    elif args.mode == "vector":
        scores, ranking = semantic, semantic_rank
    else:
        scores = rrf(lexical_rank, semantic_rank)
        ranking = np.argsort(-scores)

    selected = []
    for idx in ranking[:args.top_k]:
        row = rows[int(idx)]
        selected.append(row)
        print(f"\n[{row['document_id']}] score={float(scores[idx]):.6f} "
              f"fonte={row['fonte_arquivo']} p.{row['pagina_inicio']}-{row['pagina_fim']}")
        print(row["texto_enunciado"][:1200])

    context = "\n\n".join(
        f"FONTE: {r['tipo'].upper()} {r['numero']} ({r['orgao']}), "
        f"{r['fonte_arquivo']} p.{r['pagina_inicio']}-{r['pagina_fim']}\n{r['texto_enunciado']}"
        for r in selected
    )
    prompt = f"CONTEXTO:\n{context}\n\nPERGUNTA: {args.pergunta}"
    print("\n--- PROMPT FUNDAMENTADO ---\n" + prompt)
    if args.generate:
        print("\n--- RESPOSTA ---")
        if args.backend == "anthropic":
            print(anthropic_generate(prompt, args.anthropic_model))
        else:
            print(qwen_generate(prompt, args.qwen_path))


if __name__ == "__main__":
    main()
