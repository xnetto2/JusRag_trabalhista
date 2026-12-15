from __future__ import annotations

import argparse
from pathlib import Path

from rag_common import DOCUMENTS, INDEX_DIR
from rag_core import (
    ANTHROPIC_MODEL,
    QWEN_GGUF,
    anthropic_generate,
    build_prompt,
    qwen_generate,
    retrieve,
)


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
    parser.add_argument("--anthropic-model", default=ANTHROPIC_MODEL)
    args = parser.parse_args()

    selected = retrieve(args.pergunta, top_k=args.top_k, mode=args.mode,
                        documents=args.documents, index_dir=args.index_dir)
    for row in selected:
        print(f"\n[{row['document_id']}] score={row['_score']:.6f} "
              f"fonte={row['fonte_arquivo']} p.{row['pagina_inicio']}-{row['pagina_fim']}")
        print(row["texto_enunciado"][:1200])

    prompt = build_prompt(args.pergunta, selected)
    print("\n--- PROMPT FUNDAMENTADO ---\n" + prompt)
    if args.generate:
        print("\n--- RESPOSTA ---")
        if args.backend == "anthropic":
            print(anthropic_generate(prompt, args.anthropic_model))
        else:
            print(qwen_generate(prompt, args.qwen_path))


if __name__ == "__main__":
    main()
