"""Pipeline agêntico do JusRAG com LangGraph.

Fluxo:  START → recuperar → gerar (Qwen3-4B local) → auditar (Claude Haiku) → END

- recuperar: busca híbrida (BM25 + vetorial via RRF) e monta o contexto.
- gerar:     o Qwen3-4B, executado localmente, redige a resposta fundamentada.
- auditar:   o Claude Haiku 4.5 avalia a resposta contra o contexto (fidelidade,
             citações e alucinações) e emite um veredicto estruturado.

Uso:
    python 07_agent_graph.py "sua pergunta"
    python 07_agent_graph.py "sua pergunta" --top-k 3 --mode bm25
"""
from __future__ import annotations

import argparse
import json
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

import rag_core


class RAGState(TypedDict, total=False):
    pergunta: str
    mode: str
    top_k: int
    selected: list
    context: str
    prompt: str
    resposta: str
    auditoria: dict


def node_recuperar(state: RAGState) -> dict:
    selected = rag_core.retrieve(
        state["pergunta"], top_k=state.get("top_k", 5), mode=state.get("mode", "hybrid"))
    return {
        "selected": selected,
        "context": rag_core.build_context(selected),
        "prompt": rag_core.build_prompt(state["pergunta"], selected),
    }


def node_gerar(state: RAGState) -> dict:
    return {"resposta": rag_core.qwen_generate(state["prompt"])}


def node_auditar(state: RAGState) -> dict:
    if not rag_core.audit_available():
        return {"auditoria": {"veredicto": "NAO_AUDITADO",
            "comentario": "Sem credencial (OPENROUTER_API_KEY/ANTHROPIC_API_KEY); auditoria pulada."}}
    auditoria = rag_core.audit_answer(state["pergunta"], state["context"], state["resposta"])
    return {"auditoria": auditoria}


def build_graph():
    g = StateGraph(RAGState)
    g.add_node("recuperar", node_recuperar)
    g.add_node("gerar", node_gerar)
    g.add_node("auditar", node_auditar)
    g.add_edge(START, "recuperar")
    g.add_edge("recuperar", "gerar")
    g.add_edge("gerar", "auditar")
    g.add_edge("auditar", END)
    return g.compile()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline agêntico JusRAG (LangGraph).")
    parser.add_argument("pergunta")
    parser.add_argument("--mode", choices=("bm25", "vector", "hybrid"), default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    app = build_graph()
    final = app.invoke({"pergunta": args.pergunta, "mode": args.mode, "top_k": args.top_k})

    print("\n=== FONTES RECUPERADAS ===")
    for r in final["selected"]:
        print(f"[{r['document_id']}] {r['tipo'].upper()} {r['numero']} "
              f"({r['orgao']}) p.{r['pagina_inicio']}-{r['pagina_fim']}  score={r['_score']:.4f}")

    print("\n=== RESPOSTA (Qwen3-4B) ===")
    print(final["resposta"])

    print("\n=== AUDITORIA (Claude Haiku) ===")
    print(json.dumps(final["auditoria"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
