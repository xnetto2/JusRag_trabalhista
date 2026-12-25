"""Núcleo reutilizável do JusRAG: recuperação, geração e auditoria.

Importável tanto pela CLI (06_query_rag.py) quanto pelo grafo agêntico
(07_agent_graph.py).
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from rag_common import ROOT, DOCUMENTS, INDEX_DIR, load_json, read_parquet, tokenize


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Carrega variáveis de um arquivo .env (sem sobrescrever o ambiente)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()

SYSTEM_PROMPT = ("Responda somente com base no contexto. Cite tipo e número do enunciado. "
    "Se o contexto não bastar, declare isso.")
AUDIT_SYSTEM = ("Você é um auditor jurídico rigoroso e independente. Avalie a resposta de "
    "outro modelo estritamente contra o contexto fornecido, sem usar conhecimento externo.")
QWEN_GGUF = Path(os.environ.get("QWEN_GGUF_PATH",
    r"C:\LLMs\Qwen\Qwen3-4B-GGUF\Qwen3-4B-Q4_K_M.gguf"))
ANTHROPIC_MODEL = "claude-haiku-4-5"
OPENROUTER_MODEL = os.environ.get("OPENROUTER_AUDIT_MODEL", "anthropic/claude-haiku-4.5")
RERANKER_MODEL = os.environ.get("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")


def audit_available() -> bool:
    """True se há alguma credencial de auditoria (OpenRouter ou Anthropic)."""
    return bool(os.environ.get("OPENROUTER_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"))


# --------------------------------------------------------------------------- #
# Recuperação
# --------------------------------------------------------------------------- #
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


# Caches de modelos: evitam recarregar a cada consulta (essencial na avaliação).
_ST_CACHE: dict = {}
_QWEN_CACHE: dict = {}
_RERANKER_CACHE: dict = {}


def _get_reranker(name: str, device: str = "cpu"):
    key = (name, device)
    if key not in _RERANKER_CACHE:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            raise SystemExit("Instale sentence-transformers para o reranking: "
                "pip install sentence-transformers")
        _RERANKER_CACHE[key] = CrossEncoder(name, max_length=512, device=device)
    return _RERANKER_CACHE[key]


def _get_st_model(name: str):
    if name not in _ST_CACHE:
        from sentence_transformers import SentenceTransformer
        _ST_CACHE[name] = SentenceTransformer(name)
    return _ST_CACHE[name]


def _get_llama(model_path, n_gpu_layers: int = -1, n_ctx: int = 8192):
    """Carrega (e cacheia) um GGUF via llama.cpp. n_gpu_layers=-1 descarrega tudo
    na GPU; use um valor parcial quando o modelo não couber na VRAM."""
    key = (str(model_path), n_gpu_layers, n_ctx)
    if key not in _QWEN_CACHE:
        if not Path(key[0]).exists():
            raise SystemExit(f"Modelo GGUF não encontrado em {key[0]}.")
        try:
            from llama_cpp import Llama
        except ImportError:
            raise SystemExit("Instale llama-cpp-python para a geração local: "
                "pip install llama-cpp-python")
        _QWEN_CACHE[key] = Llama(model_path=key[0], n_ctx=n_ctx,
                                 n_gpu_layers=n_gpu_layers, verbose=False)
    return _QWEN_CACHE[key]


def retrieve(pergunta: str, top_k: int = 5, mode: str = "hybrid",
             documents: Path = DOCUMENTS, index_dir: Path = INDEX_DIR) -> list[dict]:
    """Recupera os top_k documentos mais relevantes (bm25 | vector | hybrid)."""
    rows = read_parquet(documents)
    bm25 = load_json(index_dir / "bm25.json")
    lexical = bm25_scores(pergunta, bm25)
    lexical_rank = np.argsort(-lexical)

    if mode != "bm25":
        vector_config = load_json(index_dir / "vector_config.json")
        embeddings = np.load(index_dir / "embeddings.npy")
        model = _get_st_model(vector_config["model"])
        enc = {}
        if getattr(model, "prompts", None) and "query" in model.prompts:
            enc["prompt_name"] = "query"  # modelos instruction-aware (ex.: Qwen3-Embedding)
        query_vector = model.encode([pergunta], normalize_embeddings=True, **enc)[0]
        semantic = embeddings @ query_vector
        semantic_rank = np.argsort(-semantic)

    if mode == "bm25":
        scores, ranking = lexical, lexical_rank
    elif mode == "vector":
        scores, ranking = semantic, semantic_rank
    else:
        scores = rrf(lexical_rank, semantic_rank)
        ranking = np.argsort(-scores)

    selected = []
    for idx in ranking[:top_k]:
        row = dict(rows[int(idx)])
        row["_score"] = float(scores[idx])
        selected.append(row)
    return selected


def rerank(pergunta: str, candidatos: list[dict], top_k: int = 5,
           name: str = RERANKER_MODEL, device: str = "cpu") -> list[dict]:
    """2ª etapa de recuperação: reordena os candidatos da 1ª etapa com um
    cross-encoder (lê pergunta + trecho JUNTOS, muito mais preciso que o
    bi-encoder) e corta no top_k. Use um pool maior em retrieve() antes.

    device='cpu' por padrão: evita disputar VRAM com o gerador GGUF residente
    na GPU (mesmo motivo do BERTScore na avaliação). O cross-encoder é pequeno
    (~560M no bge-reranker-v2-m3), então roda bem em CPU sobre uma lista curta."""
    if not candidatos:
        return []
    ce = _get_reranker(name, device=device)
    pares = [(pergunta, r["texto_enunciado"]) for r in candidatos]
    scores = ce.predict(pares)
    ordem = sorted(range(len(candidatos)), key=lambda i: scores[i], reverse=True)
    reordenados = []
    for i in ordem[:top_k]:
        r = dict(candidatos[i])
        r["_rerank_score"] = float(scores[i])
        reordenados.append(r)
    return reordenados


# Teto de caracteres por trecho ao montar o contexto. O corpus tem 2 registros
# com erro de extração (SÚMULA 463 e OJ-SDC-38 absorveram o resto do PDF: ~440k e
# ~380k chars), cujo enunciado real está no início. O maior enunciado legítimo
# tem 8.326 chars, então 8.000 preserva praticamente todos e só poda esses outliers
# — evitando estourar o contexto do gerador (bug só aparecia na geração).
MAX_CHUNK_CHARS = 8000


def _chunk_text(r: dict) -> str:
    txt = r["texto_enunciado"] or ""
    if len(txt) > MAX_CHUNK_CHARS:
        txt = txt[:MAX_CHUNK_CHARS] + " […]"
    return txt


def build_context(selected: list[dict]) -> str:
    return "\n\n".join(
        f"FONTE: {r['tipo'].upper()} {r['numero']} ({r['orgao']}), "
        f"{r['fonte_arquivo']} p.{r['pagina_inicio']}-{r['pagina_fim']}\n{_chunk_text(r)}"
        for r in selected
    )


def build_prompt(pergunta: str, selected: list[dict]) -> str:
    return f"CONTEXTO:\n{build_context(selected)}\n\nPERGUNTA: {pergunta}"


# --------------------------------------------------------------------------- #
# Geração
# --------------------------------------------------------------------------- #
def _post_json(request, retries: int = 4, timeout: int = 120) -> dict:
    """POST HTTP com retry/backoff — tolera blips de rede (ex.: RemoteDisconnected)
    que, numa avaliação longa, não podem derrubar a execução inteira."""
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except Exception as e:  # URLError, RemoteDisconnected, timeout, etc.
            last = e
            if attempt < retries - 1:
                time.sleep(2 ** attempt)  # 1s, 2s, 4s...
    raise last


def anthropic_generate(prompt: str, model: str = ANTHROPIC_MODEL,
                       system: str = SYSTEM_PROMPT, max_tokens: int = 1024) -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("Defina ANTHROPIC_API_KEY para usar a API Anthropic.")
    body = json.dumps({
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    request = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, method="POST",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    data = _post_json(request)
    return "\n".join(x["text"] for x in data["content"] if x["type"] == "text")


def openrouter_generate(prompt: str, model: str = OPENROUTER_MODEL,
                        system: str = SYSTEM_PROMPT, max_tokens: int = 1024) -> str:
    """Chama o OpenRouter (API compatível com OpenAI). O modelo é o slug, ex.:
    'anthropic/claude-haiku-4.5'. Veja https://openrouter.ai/models."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("Defina OPENROUTER_API_KEY (ex.: no arquivo .env).")
    body = json.dumps({
        "model": model,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }).encode("utf-8")
    request = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",
        data=body, method="POST",
        headers={"Authorization": f"Bearer {key}", "content-type": "application/json"})
    data = _post_json(request)
    return data["choices"][0]["message"]["content"]


def _strip_think(raw: str) -> str:
    # Remove o bloco de raciocínio <think>...</think> (Qwen3); a resposta final é
    # o que vem depois. Se nada vier depois, usa o conteúdo sem as tags.
    if "</think>" in raw:
        txt = raw.rsplit("</think>", 1)[-1].strip()
    else:
        txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    return txt or re.sub(r"</?think>", "", raw).strip()


def local_generate(prompt: str, model_path, *, no_think: bool = False,
                   system_in_user: bool = False, n_gpu_layers: int = -1,
                   n_ctx: int = 8192) -> str:
    """Geração com um GGUF local (llama.cpp). Genérico: serve Qwen, Gemma etc.
    - no_think: anexa ' /no_think' ao system (Qwen3) para suprimir o raciocínio.
    - system_in_user: funde a instrução no turno do usuário, para modelos cujo
      template não tem papel 'system' (ex.: Gemma)."""
    llm = _get_llama(model_path, n_gpu_layers=n_gpu_layers, n_ctx=n_ctx)
    sys_txt = SYSTEM_PROMPT + (" /no_think" if no_think else "")
    if system_in_user:
        messages = [{"role": "user", "content": sys_txt + "\n\n" + prompt}]
    else:
        messages = [{"role": "system", "content": sys_txt},
                    {"role": "user", "content": prompt}]
    result = llm.create_chat_completion(messages=messages, max_tokens=1024, temperature=0.2)
    return _strip_think(result["choices"][0]["message"]["content"])


def qwen_generate(prompt: str, model_path: Path = QWEN_GGUF) -> str:
    return local_generate(prompt, model_path, no_think=True)


# --------------------------------------------------------------------------- #
# Auditoria (modelo externo avalia a resposta do gerador local)
# --------------------------------------------------------------------------- #
def _extract_json(raw: str) -> dict:
    raw = re.sub(r"```(?:json)?", "", raw).strip("` \n")
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        return {"veredicto": "ERRO_PARSE", "comentario": raw[:500]}
    try:
        return json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return {"veredicto": "ERRO_PARSE", "comentario": raw[:500]}


def _audit_call(instruction: str) -> str:
    """Envia a instrução de auditoria pelo backend disponível (OpenRouter > Anthropic)."""
    if os.environ.get("OPENROUTER_API_KEY"):
        return openrouter_generate(instruction, system=AUDIT_SYSTEM, max_tokens=800)
    if os.environ.get("ANTHROPIC_API_KEY"):
        return anthropic_generate(instruction, system=AUDIT_SYSTEM, max_tokens=800)
    raise SystemExit("Defina OPENROUTER_API_KEY ou ANTHROPIC_API_KEY para auditar.")


def audit_answer(pergunta: str, context: str, resposta: str) -> dict:
    """Audita a resposta do gerador local contra o contexto (Claude Haiku via
    OpenRouter ou API Anthropic, conforme a credencial disponível)."""
    instruction = (
        "Audite a RESPOSTA de um assistente jurídico quanto a três critérios:\n"
        "1. FIDELIDADE: toda afirmação tem suporte no CONTEXTO (sem conhecimento externo)?\n"
        "2. CITAÇÕES: o tipo e o número dos enunciados citados estão corretos?\n"
        "3. ALUCINAÇÃO: há algo inventado ou não sustentado pelo CONTEXTO?\n\n"
        "Responda SOMENTE com um objeto JSON, sem texto fora dele:\n"
        '{"veredicto": "APROVADO" | "APROVADO_COM_RESSALVAS" | "REPROVADO", '
        '"fundamentacao_ok": true/false, "citacoes_ok": true/false, '
        '"problemas": ["..."], "comentario": "síntese em uma frase"}\n\n'
        f"CONTEXTO:\n{context}\n\nPERGUNTA:\n{pergunta}\n\nRESPOSTA A AUDITAR:\n{resposta}"
    )
    return _extract_json(_audit_call(instruction))
