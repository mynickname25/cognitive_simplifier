# -*- coding: utf-8 -*-
"""app.py — веб-интерфейс Streamlit. Запуск: streamlit run app.py"""
from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from analyzer import get_analyzer, report_to_json
from metrics import analyze_summary, compare, export_markdown, metrics_dataframe
from simplifier import DEFAULT_MODEL, LEVELS, OLLAMA_URL, list_models, simplify

SAMPLES_DIR = Path(__file__).parent / "sample_texts"

st.set_page_config(page_title="Анализатор когнитивной сложности", page_icon="🧠", layout="wide")
st.markdown("""
<style>
.box{max-height:520px;overflow-y:auto;padding:14px;border:1px solid #cbd5e1;border-radius:10px;line-height:1.7}
mark.hard{background:#fecaca;color:#111;border-radius:4px;padding:1px 2px}
span.term{background:#bfdbfe;color:#111;border-bottom:2px solid #3b82f6;border-radius:3px;padding:0 2px}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Загрузка моделей Natasha (первый запуск ~20–60 с)…")
def load_analyzer():
    return get_analyzer()


def _load_sample():
    name = st.session_state.get("sample_name")
    if name:
        st.session_state["source_text"] = (SAMPLES_DIR / name).read_text(encoding="utf-8")


def highlight_html(report: dict) -> str:
    """Подсветка: красным — проблемные предложения, синим — термины-барьеры."""
    text = report["clean_text"]
    forms = sorted({f for t in report["cognitive_barriers"] for f in t["forms"]}, key=len, reverse=True)
    term_re = re.compile(r"(?<![\w-])(" + "|".join(map(re.escape, forms)) + r")(?![\w-])", re.I) if forms else None

    def mark_terms(seg: str) -> str:
        seg = html.escape(seg)
        return term_re.sub(r'<span class="term">\1</span>', seg) if term_re else seg

    out, pos = [], 0
    for s in sorted(report["sentences"], key=lambda x: x["start"]):
        out.append(mark_terms(text[pos:s["start"]]))
        seg = mark_terms(text[s["start"]:s["end"]])
        if s["problematic"]:
            out.append(f'<mark class="hard" title="{html.escape("; ".join(s["reasons"]))}">{seg}</mark>')
        else:
            out.append(seg)
        pos = s["end"]
    out.append(mark_terms(text[pos:]))
    return "".join(out).replace("\n", "<br><br>")


def comparison_chart(cmp: dict) -> go.Figure:
    keys = [("fre", "FRE ↑"), ("asl", "Длина предложения ↓"),
            ("syntactic_score", "Синт. сложность ↓"), ("ttr", "TTR")]
    fig = make_subplots(rows=1, cols=len(keys), subplot_titles=[k[1] for k in keys])
    for i, (k, _) in enumerate(keys, start=1):
        m = cmp["metrics"][k]
        fig.add_trace(go.Bar(x=["Исходный текст", "Конспект"], y=[m["before"], m["after"]],
                             marker_color=["#94a3b8", "#3b82f6"],
                             text=[f"{m['before']:.2f}", f"{m['after']:.2f}"],
                             textposition="outside", showlegend=False), row=1, col=i)
    fig.update_layout(height=360, margin=dict(t=50, b=20, l=10, r=10))
    return fig


def run_pipeline(text, level, model, force_fallback):
    analyzer = load_analyzer()
    before = analyzer.analyze(text)
    res = simplify(text, before, level=level, model=model, analyzer=analyzer,
                   force_fallback=force_fallback)
    after = analyze_summary(analyzer, res["summary"])
    cmp = compare(before, after, before["cognitive_barriers"], analyzer,
                  res["summary"], res["glossary"])
    return {"before": before, "after": after, "res": res, "cmp": cmp,
            "level": level, "model": model}


# ------------------------------- Сайдбар -----------------------------------
with st.sidebar:
    st.header("⚙️ Настройки")
    level = st.selectbox("Уровень упрощения", list(LEVELS))
    models = list_models()
    if models:
        idx = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
        model = st.selectbox("Модель Ollama", models, index=idx)
        st.success("Ollama запущена", icon="✅")
    else:
        model = st.text_input("Модель Ollama", DEFAULT_MODEL)
        st.warning(f"Ollama недоступна ({OLLAMA_URL}). Будет демо-режим без нейросети.", icon="⚠️")
    force_fb = st.checkbox("Только демо-режим (без LLM)", value=False)
    st.divider()
    samples = sorted(p.name for p in SAMPLES_DIR.glob("*.txt")) if SAMPLES_DIR.exists() else []
    if samples:
        st.selectbox("Тестовый пример", samples, key="sample_name")
        st.button("📄 Загрузить пример", on_click=_load_sample)
    else:
        st.caption("Папка sample_texts пуста.")

# ----------------------------- Основная область ----------------------------
st.title("🧠 Анализатор когнитивной сложности учебных текстов")
st.caption("Классический NLP (Natasha) измеряет сложность и управляет нейросетью; "
           "затем результат проверяется теми же метриками.")

st.text_area("Исходный учебный текст", key="source_text", height=200,
             placeholder="Вставьте фрагмент учебника или загрузите пример в боковой панели…")

if st.button("🚀 Проанализировать и упростить", type="primary"):
    src = st.session_state.get("source_text", "").strip()
    if len(src) < 40:
        st.error("Введите текст (хотя бы пару предложений).")
    else:
        try:
            with st.spinner("Анализ → генерация конспекта → проверка метрик… (LLM на CPU может занять 1–3 мин)"):
                st.session_state["result"] = run_pipeline(src, level, model, force_fb)
                st.session_state["result"]["source"] = src
        except Exception as e:
            st.session_state.pop("result", None)
            st.error(f"Не удалось обработать текст: {e}")

R = st.session_state.get("result")
if R:
    before, after, res, cmp = R["before"], R["after"], R["res"], R["cmp"]
    for w in res["warnings"]:
        st.warning(w)

    left, right = st.columns(2)
    with left:
        st.subheader("Исходный текст")
        st.caption("🟥 проблемные предложения (наведите курсор — причина) · 🟦 термины-барьеры")
        st.markdown(f'<div class="box">{highlight_html(before)}</div>', unsafe_allow_html=True)
    with right:
        st.subheader("Адаптивный конспект")
        with st.container(border=True):
            st.markdown(res["summary"])
        st.subheader("📘 Глоссарий")
        if res["glossary"]:
            for g in res["glossary"]:
                st.markdown(f"**{g['term']}** — {g['definition']}")
        else:
            st.info("Глоссарий не получен от модели.")

    st.divider()
    st.subheader("📊 Дашборд метрик (до → после)")
    m, t = cmp["metrics"], cmp["terms"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Индекс Флеша–Кинкейда (FRE)", f"{m['fre']['after']:.1f}", f"{m['fre']['delta_pct']:+.1f}%")
    c2.metric("Средняя длина предложения", f"{m['asl']['after']:.1f} сл.",
              f"{m['asl']['delta']:+.1f} сл.", delta_color="inverse")
    c3.metric("Синтаксическая сложность", f"{m['syntactic_score']['after']:.2f}",
              f"{m['syntactic_score']['delta']:+.2f}", delta_color="inverse")
    c4.metric("Сохранность терминов", f"{t['retention_pct']:.0f}%",
              f"{t['kept']} из {t['total']} терминов", delta_color="off")
    if t["lost"]:
        st.caption("Потеряны термины: " + ", ".join(t["lost"]))
    st.plotly_chart(comparison_chart(cmp), use_container_width=True)

    with st.expander("🔎 Детали анализа исходного текста"):
        st.markdown("**Метрики по абзацам**")
        st.dataframe(pd.DataFrame(before["paragraphs"]).drop(columns=["text", "start"]),
                     use_container_width=True)
        st.markdown("**Проблемные предложения**")
        st.dataframe(pd.DataFrame([{"предложение": s["text"], "слов": s["n_words"], "FRE": s["fre"],
                                    "причины": "; ".join(s["reasons"])} for s in before["problem_sentences"]]),
                     use_container_width=True)
        st.markdown("**Когнитивные барьеры (термины)**")
        st.dataframe(pd.DataFrame(before["cognitive_barriers"]), use_container_width=True)
        st.markdown("**JSON-отчёт анализатора**")
        st.code(report_to_json(before), language="json")

    df = metrics_dataframe(cmp)
    md = export_markdown(R["source"], res["summary"], res["glossary"], cmp,
                         {"mode": res["mode"], "model": res["model"], "level": R["level"]})
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Отчёт (.md)", md.encode("utf-8"), "report.md", "text/markdown")
    d2.download_button("⬇️ Метрики (.csv)", df.to_csv(index=False).encode("utf-8-sig"),
                       "metrics.csv", "text/csv")