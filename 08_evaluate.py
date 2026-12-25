"""Avaliação do JusRAG: roda o conjunto de perguntas em cada sistema e mede
ROUGE-L e BERTScore contra a resposta de referência (gold).

Sistemas disponíveis (combinação de recuperação x geração):
  bm25_qwen     -> recuperação BM25        + geração Qwen3-4B (local)
  hybrid_qwen   -> recuperação híbrida RRF + geração Qwen3-4B (local)   [padrão]
  hybrid_haiku  -> recuperação híbrida RRF + geração Claude Haiku 4.5 (OpenRouter)

Uso:
  python 08_evaluate.py                         # hybrid_qwen, 60 perguntas
  python 08_evaluate.py --systems bm25_qwen,hybrid_qwen --audit
  python 08_evaluate.py --limit 5               # teste rápido em 5 perguntas
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import rag_core

QUESTIONS = Path("avaliacao/perguntas_avaliacao.csv")
OUT_DIR = Path("avaliacao/resultados")

SYSTEMS = {
    "bm25_qwen": ("bm25", "qwen"),
    "hybrid_qwen": ("hybrid", "qwen"),
    "hybrid_haiku": ("hybrid", "api"),
    "hybrid_local": ("hybrid", "local"),  # gerador GGUF arbitrário via --gguf (ex.: Gemma)
}


def load_questions(path: Path, limit: int | None) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    return rows[:limit] if limit else rows


def answer(pergunta: str, mode: str, backend: str, documents, index_dir,
           gguf=None, ngl=-1, nctx=8192, top_k=5,
           rerank=False, pool=30, reranker_model=None):
    """Recupera, (opcionalmente) reordena por cross-encoder e gera. Devolve
    (resposta, selected) — o selected é reaproveitado pela auditoria para que
    ela avalie exatamente o contexto que foi para o gerador."""
    # Com rerank: a 1ª etapa traz um pool maior e o cross-encoder corta no top_k.
    k_first = pool if rerank else top_k
    selected = rag_core.retrieve(pergunta, top_k=k_first, mode=mode,
                                 documents=documents, index_dir=index_dir)
    if rerank:
        selected = rag_core.rerank(pergunta, selected, top_k=top_k,
                                   name=reranker_model or rag_core.RERANKER_MODEL)
    prompt = rag_core.build_prompt(pergunta, selected)
    if backend == "qwen":
        resp = rag_core.qwen_generate(prompt)
    elif backend == "local":
        resp = rag_core.local_generate(prompt, gguf, system_in_user=True,
                                       n_gpu_layers=ngl, n_ctx=nctx)
    else:
        resp = rag_core.openrouter_generate(prompt)
    return resp, selected


def make_metrics():
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

    def rouge_l(pred: str, ref: str) -> float:
        return scorer.score(ref, pred)["rougeL"].fmeasure

    def bert_batch(preds: list[str], refs: list[str]) -> list[float]:
        from bert_score import score
        # device="cpu": evita colisão de VRAM com o gerador local (GGUF) ainda
        # residente na GPU — no 14B com nctx grande, o BERTScore dava CUDA OOM.
        _, _, f1 = score(preds, refs, lang="pt", verbose=False,
                         rescale_with_baseline=False, device="cpu")
        return [float(x) for x in f1]

    return rouge_l, bert_batch


def main() -> None:
    ap = argparse.ArgumentParser(description="Avaliação ROUGE-L / BERTScore do JusRAG.")
    ap.add_argument("--systems", default="hybrid_qwen",
        help="Lista separada por vírgula: " + ", ".join(SYSTEMS))
    ap.add_argument("--questions", type=Path, default=QUESTIONS)
    ap.add_argument("--documents", type=Path, default=rag_core.DOCUMENTS,
        help="Parquet do corpus/chunks (p. ex. um índice fixo).")
    ap.add_argument("--index-dir", type=Path, default=rag_core.INDEX_DIR,
        help="Diretório do índice (bm25.json/embeddings.npy).")
    ap.add_argument("--label", default="", help="Sufixo para nomear as saídas (ex.: fixo_1000_200).")
    ap.add_argument("--gguf", type=Path, default=None, help="Caminho do GGUF para o backend 'local' (ex.: Gemma).")
    ap.add_argument("--ngl", type=int, default=-1, help="n_gpu_layers do backend 'local' (-1 = tudo na GPU).")
    ap.add_argument("--nctx", type=int, default=8192, help="n_ctx do backend 'local'.")
    ap.add_argument("--top-k", type=int, default=5, help="Nº de trechos que vão ao gerador (top-k).")
    ap.add_argument("--rerank", action="store_true",
        help="Ativa a 2ª etapa de recuperação (cross-encoder) antes de cortar no top-k.")
    ap.add_argument("--pool", type=int, default=30,
        help="Candidatos da 1ª etapa (híbrido) antes do reranking. Só com --rerank.")
    ap.add_argument("--reranker-model", default=None,
        help="Modelo cross-encoder (padrão: bge-reranker-v2-m3).")
    ap.add_argument("--limit", type=int, default=None, help="Avaliar só as N primeiras perguntas.")
    ap.add_argument("--audit", action="store_true", help="Também roda a auditoria do Haiku por resposta.")
    args = ap.parse_args()
    suf = f"__{args.label}" if args.label else ""

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    for s in systems:
        if s not in SYSTEMS:
            raise SystemExit(f"Sistema desconhecido: {s}. Opções: {', '.join(SYSTEMS)}")
    if any(SYSTEMS[s][1] == "local" for s in systems) and not args.gguf:
        raise SystemExit("O sistema 'hybrid_local' requer --gguf <caminho do GGUF>.")

    questions = load_questions(args.questions, args.limit)
    rouge_l, bert_batch = make_metrics()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    resumo = []
    for sys_name in systems:
        mode, backend = SYSTEMS[sys_name]
        print(f"\n=== Sistema: {sys_name}  (recuperação={mode}, geração={backend}) ===")
        preds, refs, meta = [], [], []
        for i, q in enumerate(questions, 1):
            resp, selected = answer(q["pergunta"], mode, backend, args.documents, args.index_dir,
                          gguf=args.gguf, ngl=args.ngl, nctx=args.nctx, top_k=args.top_k,
                          rerank=args.rerank, pool=args.pool, reranker_model=args.reranker_model)
            preds.append(resp)
            refs.append(q["resposta_referencia_gold"])
            veredicto = ""
            if args.audit and rag_core.audit_available():
                try:
                    ctx = rag_core.build_context(selected)  # mesmo contexto que foi ao gerador
                    veredicto = rag_core.audit_answer(q["pergunta"], ctx, resp).get("veredicto", "")
                except Exception:
                    veredicto = "ERRO_AUDITORIA"  # não aborta a run inteira por um blip
            meta.append((q["id"], q["tipo"], veredicto))
            # flush=True + nova linha: progresso visível em tempo real mesmo com a
            # saída redirecionada para arquivo (log), facilitando acompanhar a run.
            print(f"  [{i}/{len(questions)}] {q['id']} ok", flush=True)
        print(flush=True)

        rouges = [rouge_l(p, r) for p, r in zip(preds, refs)]
        berts = bert_batch(preds, refs)

        res_path = OUT_DIR / f"resultados_{sys_name}{suf}.csv"
        with res_path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["id", "tipo", "rougeL", "bertscore_f1", "veredicto", "resposta_gerada"])
            for (qid, tipo, ver), rg, bt, pr in zip(meta, rouges, berts, preds):
                w.writerow([qid, tipo, f"{rg:.4f}", f"{bt:.4f}", ver, pr])

        linha = {
            "sistema": sys_name,
            "rougeL_medio": round(statistics.mean(rouges), 4),
            "bertscore_medio": round(statistics.mean(berts), 4),
            "n": len(questions),
        }
        if args.audit:
            aprov = sum(1 for _, _, v in meta if v == "APROVADO")
            linha["%aprovado"] = round(100 * aprov / len(meta), 1) if meta else 0.0
        resumo.append(linha)
        print(f"  ROUGE-L médio={linha['rougeL_medio']}  BERTScore médio={linha['bertscore_medio']}"
              + (f"  %aprovado={linha['%aprovado']}" if args.audit else ""))
        print(f"  Detalhe salvo em {res_path}")

    # resumo consolidado
    resumo_path = OUT_DIR / f"resumo_metricas{suf}.csv"
    campos = list(resumo[0].keys())
    with resumo_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos, delimiter=";")
        w.writeheader()
        w.writerows(resumo)
    print(f"\n=== RESUMO ===\nSalvo em {resumo_path}")
    for linha in resumo:
        print("  " + "  ".join(f"{k}={v}" for k, v in linha.items()))


if __name__ == "__main__":
    main()
