# [RASCUNHO SBC] O gerador medeia tudo: estudo empírico de geração e *reranking* em RAG sobre jurisprudência trabalhista do TST

> **Status:** rascunho estruturado (IMRaD/SBC) para posterior porte ao template LaTeX `sbc-template`.
> Todos os números têm origem rastreável em `avaliacao/resultados/` e no `README.md`.
> Marcadores `[...]` indicam decisão/escrita pendente do grupo.

**Autores:** Alexandre Garcia Bezerra, Alexandre Hugo S. S. Netto, Antônio de Pádua Dantas, Rafael Monteiro da Cruz
**Orientador:** Prof. Marcelo Pita — Mestrado IDP, IA Generativa
**Repositório:** github.com/xnetto2/JusRag_trabalhista

---

## Resumo (100–150 palavras)

Sistemas de *Retrieval-Augmented Generation* (RAG) são apontados como caminho para
reduzir alucinações de LLMs no domínio jurídico, mas qual componente do *pipeline*
mais determina a qualidade da resposta? Avaliamos, sobre um corpus fechado de 899
enunciados vigentes do TST (Súmulas, Orientações Jurisprudenciais e teses de IRR) e
um *gold standard* de 100 perguntas, cinco geradores (Qwen3-4B, Qwen3-14B,
Mistral NeMo 12B, Gemma-3-12B e Claude Haiku 4.5) sob recuperação híbrida
(BM25 + embeddings via RRF), variando *chunking*, modelo de *embedding*, `top-k` e
*reranking* por *cross-encoder*. O **gerador** é o fator dominante: modelos de 12 B
locais alcançam ou superam a API. O *reranking* eleva a **fidelidade** nos geradores
capazes (Gemma 89→94%, NeMo 80→87%), mas é **neutro-a-negativo** no Qwen3-14B — ou
seja, melhora a recuperação, porém **só um gerador capaz a converte em qualidade**.

*(Abstract em inglês a produzir se o template exigir — [...])*

---

## 1. Introdução

A adoção de *Large Language Models* (LLMs) na pesquisa jurídica esbarra na
**alucinação**: respostas fluentes, porém com fontes inexistentes ou conteúdo não
sustentado. Estudos recentes mostram que mesmo ferramentas jurídicas comerciais
baseadas em RAG alucinam de forma relevante [Magesh et al. 2025]. O RAG
[Lewis et al. 2020] mitiga o problema ao ancorar a geração em documentos
recuperados, mas o *pipeline* tem muitos componentes (segmentação, *embedding*,
recuperação, `top-k`, gerador, auditoria) e **não é claro qual deles mais pesa** na
qualidade final — questão prática central para quem monta um sistema com recursos
limitados.

Este trabalho investiga essa questão em um cenário realista e reprodutível:
jurisprudência trabalhista consolidada do Tribunal Superior do Trabalho (TST),
executada majoritariamente em *hardware* de consumo.

**Pergunta de pesquisa.** Em um RAG sobre corpus jurídico pré-segmentado e de
domínio fechado, qual componente do *pipeline* mais determina a qualidade e a
fidelidade das respostas — e como os componentes de recuperação interagem com o
gerador?

**Hipóteses.**
- **H1.** O **gerador** é o principal determinante da qualidade (acima de *chunking*
  e *embedding*).
- **H2.** O *reranking* melhora a recuperação e, com isso, a **fidelidade** — mas o
  ganho é **dependente do gerador**.
- **H3.** O efeito do `top-k` **interage com a capacidade do gerador** (mais contexto
  só ajuda quem o aproveita).

**Contribuições.**
1. Um **corpus fechado e versionado** de 899 enunciados vigentes do TST e um
   *gold standard* de 100 perguntas (incluindo perguntas *negativas*), aberto no
   repositório.
2. Um **protocolo de avaliação** combinando métricas semânticas (ROUGE-L, BERTScore)
   e **auditoria independente** de fidelidade por LLM-as-a-Judge (Claude Haiku 4.5).
3. Uma **avaliação fatorial** de cinco geradores contra variações de *chunking*,
   *embedding*, `top-k` e *reranking*.
4. O achado — com **contraexemplo explícito** — de que *o reranking melhora a
   recuperação, mas só um gerador capaz a transforma em qualidade*.

**Achado principal.** O **gerador medeia tudo**: melhorias de recuperação
(*reranking*, `top-k`) só se convertem em qualidade quando o gerador é capaz de
aproveitá-las; no Qwen3-14B, as métricas semânticas permanecem inertes em todas as
configurações.

---

## 2. Trabalhos relacionados

*(enxugar para short paper; agrupar por tema e posicionar a contribuição)*

- **Fundamentos de RAG.** RAG [Lewis et al. 2020]; recuperação ativa/iterativa
  [Jiang et al. 2023]; variantes com grafo [Hu et al. 2025]. Vulnerabilidades do RAG
  em domínios intensivos em conhecimento [Xian et al. 2025].
- **RAG jurídico.** *Surveys* e sistemas voltados a precisão/interpretabilidade
  [Hindi et al. 2025; Wahidur et al. 2025]; incorporação de estrutura legal
  [Ho et al. 2025]; recuperação confiável em grandes bases [Reuter et al. 2025];
  abordagens baseadas em caso [Wiratunga et al. 2024] e multiagente com precedentes
  [Singh 2025]; limitações estruturais/causais do RAG jurídico [de Martim 2025].
- **Confiabilidade e alucinação.** Avaliação de ferramentas jurídicas
  [Magesh et al. 2025].
- **Benchmarks.** LegalBench-RAG [Pipitone and Houir Alami 2024].

**Posicionamento.** Diferente dos trabalhos que propõem *uma* arquitetura, nosso foco
é **ablativo**: isolar a contribuição de cada componente do *pipeline* e, em especial,
caracterizar a **interação entre recuperação (reranking/top-k) e gerador** — ponto
pouco explorado nos *surveys*. [checar se algum dos PDFs faz ablação semelhante — [...]]

---

## 3. Metodologia

### 3.1 Corpus

Corpus fechado dos enunciados **vigentes** do TST, extraídos dos documentos oficiais
e filtrados por situação (excluídos os cancelados): **899 enunciados** — 305 Súmulas,
384 Orientações Jurisprudenciais (OJs) e 210 teses de Incidente de Resolução de
Recursos Repetitivos (IRR).
O corpus é **pré-segmentado em unidades curtas** (mediana de 493 caracteres por
enunciado), o que motiva o *chunking* estrutural (Seção 3.3).

### 3.2 *Gold standard*

Banco de **100 perguntas** com resposta de referência validada pelo grupo: 40 sobre
Súmulas, 34 sobre OJs, 20 sobre teses de IRR e **6 perguntas negativas** (sem
enunciado aplicável, para medir abstenção correta). *(Fase-piloto: 60 perguntas sobre
um subconjunto de 150 enunciados — Seção 4.1.)*

### 3.3 *Pipeline* RAG

- **Segmentação (*chunking*):** **estrutural** — um enunciado = um *chunk* —,
  preservando citação rastreável; comparada a *chunking* fixo (1000/200 e 500/75 via
  `RecursiveCharacterTextSplitter`).
- **Recuperação:** **híbrida**, fundindo BM25 (léxico) e *embeddings* (semântico) por
  *Reciprocal Rank Fusion* (RRF), com `top-k` ∈ {5, 11}.
- **Embeddings:** `paraphrase-multilingual-mpnet-base-v2` (768-dim), comparado a
  Qwen3-Embedding-0.6B (1024-dim).
- **Reranking (2.ª etapa):** *cross-encoder* `BAAI/bge-reranker-v2-m3` reordena um
  *pool* ampliado (30 candidatos) e corta no `top-k`.
- **Geração:** cinco modelos — Qwen3-4B, Qwen3-14B (ambos *thinking*), Mistral NeMo
  12B, Gemma-3-12B (locais, GGUF Q4_K_M via llama.cpp) e Claude Haiku 4.5 (API).
- **Auditoria:** Claude Haiku 4.5 como avaliador **independente** de fidelidade
  (LLM-as-a-Judge), emitindo veredito APROVADO / APROVADO_COM_RESSALVAS / REPROVADO.

### 3.4 Protocolo experimental (variáveis controladas)

Em cada ablação, **varia-se um único fator** e mantêm-se fixos os demais: mesma
recuperação, mesmo *gold*, temperatura 0,2, `max_tokens` 1024. *Hardware*: GPU
NVIDIA RTX 3050 6 GB (modelos de 12–14 B exigem *offload* parcial). O código de
avaliação (`08_evaluate.py`) e os resultados por pergunta são versionados.

**Ameaça metodológica declarada:** o Qwen3-4B roda com `/no_think` e o Qwen3-14B com
`<think>` (gerado e removido); o par 4 B→14 B mistura **escala + configuração de
*thinking***. Ver Seção 7.

---

## 4. Métricas

- **ROUGE-L (F1).** Sobreposição de subsequência mais longa com o *gold* (`fmeasure`
  do pacote `rouge-score`).
- **BERTScore (F1).** Similaridade semântica contextual (lang=pt, sem *baseline
  rescaling*).
- **% aprovado.** Fração de respostas com veredito APROVADO pela auditoria
  independente — proxy de **fidelidade** (ausência de alucinação frente ao contexto).

*[Validação do LLM-as-a-Judge contra amostra humana: declarar se foi feita ou mover
para limitações — [...]. Reportar N de execuções/variância — a geração usa
temperatura 0,2, logo há variância entre execuções não quantificada ainda — [...].]*

---

## 5. Resultados

### 5.1 Fase-piloto (150 enunciados, 60 perguntas): o gerador domina

Variando apenas o **gerador** (recuperação híbrida, *chunking* estrutural, `top-k=5`):

| Gerador | ROUGE-L | BERTScore | % aprovado |
|---|---|---|---|
| Qwen3-4B (`/no_think`) | 0,410 | 0,757 | 65,0% |
| Qwen3-14B (*thinking*) | 0,437 | 0,759 | 95,0% |
| Mistral NeMo 12B | 0,468 | 0,815 | 88,3% |
| Gemma-3-12B | 0,466 | 0,797 | 90,0% |
| Claude Haiku 4.5 (API) | 0,503 | 0,791 | 91,7% |

Os modelos locais de 12 B **alcançam ou superam** a API em métricas semânticas
(NeMo supera o Haiku em BERTScore: 0,815 vs 0,791). **Ablações de recuperação:** com
o Qwen3-4B as três estratégias de *chunking* empatam (~0,01, ruído); com o Gemma-3-12B
o *chunking* **passa a importar** (estrutural 0,466 vs fixo 500/75 0,343). O modelo de
*embedding* **não é o gargalo** (mpnet ≈ Qwen3-Embedding-0.6B). → **suporta H1**.

### 5.2 Corpus completo (899): geradores e `top-k`

Baselines (recuperação híbrida, `top-k=5`):

| Gerador | ROUGE-L | BERTScore | % aprovado |
|---|---|---|---|
| Qwen3-4B | 0,294 | 0,711 | 63,0% |
| Qwen3-14B | 0,347 | 0,734 | 90,0% |
| Gemma-3-12B | 0,369 | 0,746 | 89,0% |
| Mistral NeMo 12B | 0,416 | 0,789 | 80,0% |

Efeito do `top-k` (5 → 11): **dependente do gerador**. Nos Qwen praticamente não move
as métricas semânticas; no Gemma-3-12B há salto nítido (ROUGE-L 0,369 → 0,448). →
**suporta H3**.

### 5.3 *Reranking* (matriz `top-k` × *rerank*, corpus 899)

| Gerador | Recuperação | `top-k` | ROUGE-L | BERTScore | % aprovado | OJs (ROUGE-L) |
|---|---|---|---|---|---|---|
| Gemma-3-12B | híbrida | 5 | 0,369 | 0,746 | 89,0% | 0,382 |
| Gemma-3-12B | híbrida | 11 | 0,448 | 0,787 | 91,0% | — |
| Gemma-3-12B | híbrida + rerank | 5 | 0,403 | 0,764 | **94,0%** | 0,401 |
| **Gemma-3-12B** | **híbrida + rerank** | **11** | **0,461** | **0,794** | 91,0% | **0,439** |
| Mistral NeMo 12B | híbrida | 5 | 0,416 | 0,789 | 80,0% | 0,368 |
| Mistral NeMo 12B | híbrida | 11 | 0,435 | 0,800 | 83,0% | 0,387 |
| Mistral NeMo 12B | híbrida + rerank | 5 | 0,425 | 0,798 | 87,0% | 0,347 |
| Mistral NeMo 12B | híbrida + rerank | 11 | 0,446 | 0,806 | 84,0% | 0,401 |
| Qwen3-14B | híbrida | 5 | 0,347 | 0,734 | 90,0% | 0,316 |
| Qwen3-14B | híbrida | 11 | 0,353 | 0,739 | 86,0% | — |
| Qwen3-14B | híbrida + rerank | 5 | 0,348 | 0,733 | 86,0% | 0,303 |
| Qwen3-14B | híbrida + rerank | 11 | 0,349 | 0,740 | 89,0% | 0,306 |

- **Gemma / NeMo:** o *reranking* **eleva a fidelidade** (Gemma 89→94%; NeMo 80→87% em
  `k=5`) e, combinado a `k=11`, dá as melhores métricas semânticas. Melhor
  configuração geral: **Gemma + rerank + `k=11`** (0,461 / 0,794 / 91%; OJs 0,439).
- **Qwen3-14B (contraexemplo):** a semântica fica **travada em ~0,35 / ~0,74 nas
  quatro configurações** — nem *rerank* nem `top-k` movem o gerador.

→ **suporta H2** (e reforça H1): o contexto reranqueado é idêntico entre geradores; a
diferença é **exclusivamente o gerador**.

---

## 6. Discussão

O conjunto das ablações converge para uma tese única: **o gerador define o teto de
qualidade** e **medeia** o efeito dos componentes de recuperação. Três evidências se
reforçam: (i) o salto 4 B → 12–14 B domina qualquer variação de *chunking*/*embedding*;
(ii) o `top-k` só rende em geradores que aproveitam contexto longo; (iii) o *reranking*
— que melhora objetivamente a recuperação (visível no *tipo-gargalo*, as OJs, no Gemma:
0,382 → 0,439) — **não produz ganho** em um gerador que não o aproveita (Qwen3-14B).

Distinguem-se dois efeitos **ortogonais e combináveis** nos geradores capazes: o
*reranking* atua sobre a **fidelidade** (precisão do contexto ⇒ menos alucinação) e o
`top-k` sobre as **métricas semânticas** (volume de contexto relevante). Daí o
*trade-off* prático: `rerank + k=5` para **máxima fidelidade**; `rerank + k=11` para
**máxima qualidade semântica**.

**Síntese:** *o reranking melhora a recuperação, mas só um gerador capaz transforma
isso em qualidade.*

---

## 7. Ameaças à validade / Limitações

- **Variância não quantificada.** Geração a temperatura 0,2; falta reportar N de
  execuções e dispersão. *[executar repetições — [...]]*
- **LLM-as-a-Judge.** A fidelidade é medida por um único auditor (Haiku); diferentes
  verificadores produzem taxas distintas de "não suportado". Validação contra amostra
  humana pendente. No sistema `hybrid_haiku`, gerador e auditor são da mesma família —
  o % aprovado deve ser lido com cautela.
- **Escala × *thinking* (Qwen).** O par 4 B→14 B confunde escala e configuração de
  *thinking*.
- **Métricas semânticas e *negativas*.** ROUGE-L é ruidoso em tipos de baixo *n* (OJs
  n=34) e penaliza perguntas *negativas* (resposta curta de abstenção).
- **Qualidade de dados.** Dois registros com erro de extração (SÚMULA 463 e OJ-SDC-38)
  foram tratados por truncamento a 8.000 caracteres no contexto; os demais 897
  permanecem íntegros.
- **Hardware.** *Self-hosting* em RTX 3050 6 GB (modelos 12–14 B em *offload* parcial)
  — restrição de ambiente, não do método.

---

## 8. Conclusão e trabalhos futuros

Mostramos empiricamente que, em RAG jurídico de domínio fechado, **o gerador é o
principal determinante** e **medeia** os ganhos de recuperação: *reranking* e `top-k`
só se convertem em qualidade quando o gerador os aproveita. O melhor arranjo observado
foi **Gemma-3-12B com *reranking* e `top-k=11`**.

**Trabalhos futuros:** validação humana do auditor; repetições para variância;
*fine-tuning* (QLoRA/RAFT) do gerador para o registro jurídico; e o *pipeline*
agêntico com auditoria em laço (recuperar→gerar→auditar) como arquitetura A3.

---

## Referências

*(formato `sbcbib`/BibTeX; entradas conferidas em `Artigos/REFERENCIAS.md`)*

- de Martim, H. (2025). *Beyond Probabilistic Similarity: [...] RAG in the Legal Domain.* Preprint (Senado Federal).
- Hindi, M. et al. (2025). *Enhancing the Precision and Interpretability of RAG in Legal Technology: A Survey.* IEEE Access, v. 13.
- Ho, J.; Colby, A.; Fisher, W. (2025). *Incorporating Legal Structure in RAG: Copyright Fair Use.* arXiv:2505.02164.
- Hu, Y. et al. (2025). *GRAG: Graph Retrieval-Augmented Generation.* Findings of NAACL 2025, p. 4145–4157.
- Jiang, Z. et al. (2023). *Active Retrieval Augmented Generation* (FLARE). EMNLP 2023, p. 7969–7992.
- Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020.
- Magesh, V. et al. (2025). *Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools.* J. Empirical Legal Studies, v. 22, p. 216–242.
- Pipitone, N.; Houir Alami, G. (2024). *LegalBench-RAG.* arXiv:2408.10343.
- Reuter, M. et al. (2025). *Towards Reliable Retrieval in RAG Systems for Large Legal Datasets.* NLLP Workshop 2025, p. 17–30.
- Singh, S. K. (2025). *Precedent-Aware Multi-Agent RAG in Case Law Analysis.* IJISRT, v. 10, n. 12.
- Wahidur, R. S. M. et al. (2025). *Legal Query RAG.* IEEE Access, v. 13.
- Wiratunga, N. et al. (2024). *CBR-RAG: Case-Based Reasoning for RAG in LLMs for Legal QA.* ICCBR 2024.
- Xian, X. et al. (2025). *On the Vulnerability of Applying RAG within Knowledge-Intensive Application Domains.* ICML 2025.
- Barron, R. C. et al. (2025). *Bridging Legal Knowledge and AI: RAG with Vector Stores, Knowledge Graphs, and HNMFk.* Preprint.
- Li, H. et al. (2025). *LexRAG: Benchmarking RAG in Multi-Turn Legal Consultation.* Preprint.
