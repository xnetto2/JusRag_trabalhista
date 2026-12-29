# -*- coding: utf-8 -*-
"""Gera planilhas HTML de validacao humana do LLM-as-a-Judge.

Seleciona uma amostra de 10% (10 de 100) do banco de avaliacao, estratificada
por tipo de enunciado e garantindo variancia de veredictos, e produz dois
arquivos HTML autossuficientes (um para o mestrando, um para a advogada
trabalhista) com validacao CEGA: o avaliador humano ve pergunta + gold +
resposta gerada e emite seu proprio veredicto (Aprovado / Aprovado com
ressalvas / Reprovado) + observacao, sem ver o veredicto do juiz-LLM.

Tudo que o avaliador marca e persistido em localStorage e pode ser exportado
em JSON e CSV (para calculo posterior de concordancia Cohen's kappa).
"""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).parent
PERGUNTAS = BASE / "avaliacao" / "perguntas_avaliacao_899.csv"
RESULTADOS = BASE / "avaliacao" / "resultados" / "resultados_hybrid_local__gemma_899_rerank_k11.csv"
OUT_DIR = BASE / "avaliacao" / "validacao_humana"

SISTEMA = "Gemma-3-12B | hibrido BM25+mpnet (RRF) + rerank bge-reranker-v2-m3 | top-k=11"
FRACAO = 0.10

# cota por tipo (proporcional a composicao do corpus: 40/34/20/6 -> 4/3/2/1)
COTA_TIPO = {"sumula": 4, "oj": 3, "irr": 2, "negativa": 1}


def carregar():
    perguntas = {}
    with open(PERGUNTAS, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter=";"):
            perguntas[r["id"]] = r
    itens = []
    with open(RESULTADOS, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter=";"):
            p = perguntas[r["id"]]
            itens.append({
                "id": r["id"],
                "tipo": r["tipo"],
                "pergunta": p["pergunta"],
                "gold": p["resposta_referencia_gold"],
                "resposta_gerada": r["resposta_gerada"],
                "veredicto_llm": r["veredicto"],
                "rougeL": r["rougeL"],
                "bertscore_f1": r["bertscore_f1"],
            })
    return itens


def amostrar(itens):
    """Estratificada por tipo; escolhe a menor seed que produz >=1 nao-APROVADO
    e >=1 APROVADO na amostra (garante variancia para o kappa)."""
    por_tipo = defaultdict(list)
    for it in itens:
        por_tipo[it["tipo"]].append(it)
    for seed in range(1000):
        rng = random.Random(seed)
        amostra = []
        for tipo, cota in COTA_TIPO.items():
            pool = sorted(por_tipo[tipo], key=lambda x: x["id"])
            amostra.extend(rng.sample(pool, cota))
        vs = Counter(x["veredicto_llm"] for x in amostra)
        nao_aprov = sum(v for k, v in vs.items() if k != "APROVADO")
        if nao_aprov >= 1 and vs.get("APROVADO", 0) >= 1:
            amostra.sort(key=lambda x: x["id"])
            return seed, amostra
    raise RuntimeError("nao encontrou seed valida")


HTML = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Validacao humana - LLM-as-a-Judge | JusRAG-Trabalhista</title>
<style>
  :root {{ --bg:#0f1115; --card:#1a1d24; --ink:#e8eaed; --mut:#9aa0aa;
           --line:#2a2e37; --ok:#2e7d46; --warn:#b8860b; --bad:#a63232;
           --accent:#4f8cff; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
    font:15px/1.55 -apple-system,Segoe UI,Roboto,Arial,sans-serif; }}
  header {{ position:sticky; top:0; z-index:10; background:#12151b;
    border-bottom:1px solid var(--line); padding:14px 20px; }}
  header h1 {{ margin:0 0 4px; font-size:17px; }}
  header .sub {{ color:var(--mut); font-size:12.5px; }}
  .bar {{ display:flex; gap:10px; align-items:center; margin-top:10px; flex-wrap:wrap; }}
  .prog {{ flex:1; min-width:160px; height:8px; background:var(--line); border-radius:6px; overflow:hidden; }}
  .prog > div {{ height:100%; width:0; background:var(--accent); transition:width .25s; }}
  .count {{ font-size:12.5px; color:var(--mut); white-space:nowrap; }}
  button {{ font:inherit; cursor:pointer; border:1px solid var(--line);
    background:#232832; color:var(--ink); padding:7px 12px; border-radius:7px; }}
  button:hover {{ border-color:var(--accent); }}
  button.primary {{ background:var(--accent); border-color:var(--accent); color:#fff; }}
  main {{ max-width:900px; margin:0 auto; padding:20px; }}
  .item {{ background:var(--card); border:1px solid var(--line); border-radius:12px;
    padding:18px; margin-bottom:18px; }}
  .item.done {{ border-color:var(--ok); }}
  .meta {{ display:flex; gap:10px; align-items:center; margin-bottom:10px; flex-wrap:wrap; }}
  .badge {{ font-size:11px; padding:2px 8px; border-radius:20px; background:#232832;
    border:1px solid var(--line); color:var(--mut); text-transform:uppercase; letter-spacing:.04em; }}
  .q {{ font-weight:600; margin:2px 0 12px; }}
  .lbl {{ font-size:11.5px; text-transform:uppercase; letter-spacing:.05em; color:var(--mut); margin:12px 0 4px; }}
  .box {{ background:#121620; border:1px solid var(--line); border-radius:8px; padding:11px 13px; white-space:pre-wrap; }}
  .box.gen {{ border-left:3px solid var(--accent); }}
  .box.gold {{ border-left:3px solid #5a5a5a; }}
  .opts {{ display:flex; gap:8px; flex-wrap:wrap; margin-top:6px; }}
  .opts label {{ display:flex; align-items:center; gap:6px; padding:7px 12px; border:1px solid var(--line);
    border-radius:8px; cursor:pointer; user-select:none; }}
  .opts label:hover {{ border-color:var(--accent); }}
  .opts input {{ accent-color:var(--accent); }}
  .opts label.sel-ap {{ border-color:var(--ok); background:rgba(46,125,70,.12); }}
  .opts label.sel-re {{ border-color:var(--bad); background:rgba(166,50,50,.12); }}
  .opts label.sel-rr {{ border-color:var(--warn); background:rgba(184,134,11,.14); }}
  textarea {{ width:100%; min-height:58px; margin-top:6px; background:#121620; color:var(--ink);
    border:1px solid var(--line); border-radius:8px; padding:9px 11px; font:inherit; resize:vertical; }}
  details summary {{ cursor:pointer; color:var(--mut); font-size:12.5px; }}
  .foot {{ color:var(--mut); font-size:12px; text-align:center; padding:10px 0 40px; }}
  .saved {{ color:var(--ok); font-size:12px; }}
</style>
</head>
<body>
<header>
  <h1>Validacao humana do avaliador automatico (LLM-as-a-Judge)</h1>
  <div class="sub">Avaliador: <b>{validador}</b> &middot; Amostra de {n} itens ({frac}% do banco de 100) &middot; Sistema avaliado: {sistema}</div>
  <div class="bar">
    <div class="prog"><div id="progbar"></div></div>
    <span class="count" id="count"></span>
    <button class="primary" onclick="exportar('json')">Exportar JSON</button>
    <button onclick="exportar('csv')">Exportar CSV</button>
    <button onclick="limpar()">Limpar</button>
    <span class="saved" id="savedmsg"></span>
  </div>
</header>
<main>
  <p style="color:var(--mut);font-size:13px;margin-top:0">
    Para cada item, leia a <b>pergunta</b>, a <b>resposta de referencia</b> (elaborada por humano a partir do enunciado oficial)
    e a <b>resposta gerada pelo sistema</b>. Julgue apenas a resposta gerada, quanto a correcao juridica e aderencia a fonte:
    <b>Aprovado</b> (correta e suficiente), <b>Aprovado com ressalvas</b> (correta no essencial, com imprecisao menor) ou
    <b>Reprovado</b> (incorreta, incompleta no essencial ou sem fundamento). Use o campo de observacao quando necessario.
    Suas marcacoes sao salvas automaticamente neste navegador; ao terminar, clique em <b>Exportar</b> e envie o arquivo.
  </p>
  <div id="itens"></div>
  <div class="foot">JusRAG-Trabalhista &middot; Mestrado IDP &middot; validacao cega (o veredicto automatico nao e exibido)</div>
</main>
<script>
const VALIDADOR = {validador_js};
const STORAGE_KEY = "jusrag_valid_" + VALIDADOR.replace(/\\W+/g,"_");
const DATA = {data_json};
const OPTS = [
  ["APROVADO","Aprovado","sel-ap"],
  ["APROVADO_COM_RESSALVAS","Aprovado com ressalvas","sel-rr"],
  ["REPROVADO","Reprovado","sel-re"]
];
let estado = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");

function salvar() {{
  localStorage.setItem(STORAGE_KEY, JSON.stringify(estado));
  const m = document.getElementById("savedmsg");
  m.textContent = "salvo " + new Date().toLocaleTimeString();
  clearTimeout(window._st); window._st = setTimeout(()=>m.textContent="", 2500);
  atualizarProgresso();
}}
function atualizarProgresso() {{
  const feitos = DATA.filter(d => (estado[d.id]||{{}}).veredicto).length;
  document.getElementById("progbar").style.width = (100*feitos/DATA.length)+"%";
  document.getElementById("count").textContent = feitos + " / " + DATA.length + " avaliados";
  DATA.forEach(d => {{
    const el = document.getElementById("card_"+d.id);
    if (el) el.classList.toggle("done", !!(estado[d.id]||{{}}).veredicto);
  }});
}}
function marcar(id, ver) {{
  estado[id] = Object.assign({{}}, estado[id], {{veredicto: ver}});
  render(); salvar();
}}
function obs(id, txt) {{
  estado[id] = Object.assign({{}}, estado[id], {{observacao: txt}});
  localStorage.setItem(STORAGE_KEY, JSON.stringify(estado));
}}
function esc(s) {{ const d=document.createElement("div"); d.textContent=s==null?"":s; return d.innerHTML; }}
function render() {{
  const cont = document.getElementById("itens");
  cont.innerHTML = DATA.map((d,i) => {{
    const st = estado[d.id] || {{}};
    const opts = OPTS.map(([v,txt,cls]) => {{
      const sel = st.veredicto===v ? (" "+cls) : "";
      return `<label class="opt${{sel}}"><input type="radio" name="v_${{d.id}}" ${{st.veredicto===v?"checked":""}} onchange="marcar('${{d.id}}','${{v}}')">${{txt}}</label>`;
    }}).join("");
    return `<div class="item" id="card_${{d.id}}">
      <div class="meta"><span class="badge">item ${{i+1}}/${{DATA.length}}</span>
        <span class="badge">${{esc(d.id)}}</span><span class="badge">${{esc(d.tipo)}}</span></div>
      <div class="q">${{esc(d.pergunta)}}</div>
      <div class="lbl">Resposta de referencia (gold)</div>
      <div class="box gold">${{esc(d.gold)}}</div>
      <div class="lbl">Resposta gerada pelo sistema</div>
      <div class="box gen">${{esc(d.resposta_gerada)}}</div>
      <div class="lbl">Seu veredicto sobre a resposta gerada</div>
      <div class="opts">${{opts}}</div>
      <div class="lbl">Observacao (opcional)</div>
      <textarea placeholder="justificativa, imprecisao detectada, etc." oninput="obs('${{d.id}}', this.value)">${{esc(st.observacao||"")}}</textarea>
    </div>`;
  }}).join("");
  atualizarProgresso();
}}
function registros() {{
  return DATA.map(d => {{
    const st = estado[d.id] || {{}};
    return {{
      validador: VALIDADOR, id: d.id, tipo: d.tipo, pergunta: d.pergunta,
      veredicto_humano: st.veredicto || "", observacao: st.observacao || "",
      veredicto_llm: d.veredicto_llm, rougeL: d.rougeL, bertscore_f1: d.bertscore_f1,
      timestamp: new Date().toISOString()
    }};
  }});
}}
function baixar(nome, texto, mime) {{
  const blob = new Blob([texto], {{type: mime}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = nome; a.click();
  URL.revokeObjectURL(a.href);
}}
function exportar(fmt) {{
  const regs = registros();
  const falt = regs.filter(r => !r.veredicto_humano).length;
  if (falt && !confirm(falt+" item(ns) ainda sem veredicto. Exportar mesmo assim?")) return;
  const base = "validacao_" + VALIDADOR.replace(/\\W+/g,"_");
  if (fmt==="json") {{
    baixar(base+".json", JSON.stringify(regs, null, 2), "application/json");
  }} else {{
    const cols = ["validador","id","tipo","veredicto_humano","observacao","veredicto_llm","rougeL","bertscore_f1","timestamp"];
    const q = s => '"' + String(s==null?"":s).replace(/"/g,'""') + '"';
    const linhas = [cols.join(";")].concat(regs.map(r => cols.map(c => q(r[c])).join(";")));
    baixar(base+".csv", "\\ufeff" + linhas.join("\\r\\n"), "text/csv;charset=utf-8");
  }}
}}
function limpar() {{
  if (!confirm("Apagar todas as marcacoes deste avaliador neste navegador?")) return;
  estado = {{}}; localStorage.removeItem(STORAGE_KEY); render();
}}
render();
</script>
</body>
</html>
"""


def gerar_html(validador, itens, seed):
    data = [{
        "id": it["id"], "tipo": it["tipo"], "pergunta": it["pergunta"],
        "gold": it["gold"], "resposta_gerada": it["resposta_gerada"],
        "veredicto_llm": it["veredicto_llm"], "rougeL": it["rougeL"],
        "bertscore_f1": it["bertscore_f1"],
    } for it in itens]
    data_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return HTML.format(
        validador=validador,
        validador_js=json.dumps(validador, ensure_ascii=False),
        n=len(itens),
        frac=int(FRACAO * 100),
        sistema=SISTEMA,
        data_json=data_json,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    itens = carregar()
    seed, amostra = amostrar(itens)
    ids = [it["id"] for it in amostra]
    vs = Counter(it["veredicto_llm"] for it in amostra)
    ts = Counter(it["tipo"] for it in amostra)
    print(f"seed={seed} | n={len(amostra)} | ids={ids}")
    print(f"veredicto_llm na amostra: {dict(vs)}")
    print(f"tipo na amostra: {dict(ts)}")

    alvos = {
        "mestrando": "Mestrando (autor)",
        "advogada_trabalhista": "Advogada trabalhista",
    }
    for slug, nome in alvos.items():
        html = gerar_html(nome, amostra, seed)
        out = OUT_DIR / f"validacao_{slug}.html"
        out.write_text(html, encoding="utf-8")
        print(f"gerado: {out}")

    # manifesto reprodutivel da amostra
    manifesto = {
        "sistema": SISTEMA,
        "arquivo_resultados": RESULTADOS.name,
        "seed": seed,
        "cota_tipo": COTA_TIPO,
        "ids": ids,
        "veredicto_llm": dict(vs),
        "tipo": dict(ts),
    }
    (OUT_DIR / "manifesto_amostra.json").write_text(
        json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"gerado: {OUT_DIR / 'manifesto_amostra.json'}")


if __name__ == "__main__":
    main()
