# -*- coding: utf-8 -*-
"""
metrics.py — валидация и доказательная база (Этап 3).
Дельта эффективности «до / после» и Term Retention Rate (по леммам).
"""
from __future__ import annotations

import re
from typing import Dict, List

import pandas as pd

METRIC_NAMES = {
    "fre": "Индекс удобочитаемости FRE (выше = легче)",
    "asl": "Средняя длина предложения, слов (ниже = лучше)",
    "syntactic_score": "Синтаксическая сложность, конструкций/предложение (ниже = лучше)",
    "ttr": "Лексическое разнообразие TTR",
    "barrier_ratio": "Доля терминов-барьеров среди слов",
}


def _row(b: float, a: float) -> Dict:
    delta = a - b
    pct = delta / abs(b) * 100 if b else 0.0
    return {"before": round(b, 3), "after": round(a, 3),
            "delta": round(delta, 3), "delta_pct": round(pct, 2)}


def strip_headings(md: str) -> str:
    """Заголовки markdown ('## ...') не являются предложениями — исключаем из анализа."""
    return "\n".join(l for l in md.splitlines() if not re.match(r"^\s*#{1,6}\s", l))


def analyze_summary(analyzer, summary: str) -> Dict:
    return analyzer.analyze(strip_headings(summary))


def compare(before: Dict, after: Dict, terms: List[Dict], analyzer,
            summary: str, glossary: List[Dict] | None = None) -> Dict:
    """Сравнение отчётов + Term Retention Rate.
    Основная метрика — по тексту конспекта БЕЗ глоссария (честная оценка);
    дополнительно — с учётом терминов, вынесенных в глоссарий."""
    b, a = before["text_metrics"], after["text_metrics"]
    metrics = {k: _row(b[k], a[k]) for k in METRIC_NAMES}
    total = len(terms)
    lost = analyzer.missing_terms(terms, summary)
    gloss_text = " ".join(g["term"] for g in (glossary or []))
    lost_with_gloss = analyzer.missing_terms(terms, summary + "\n" + gloss_text)
    pct = lambda n: round(100.0 * (total - n) / total, 2) if total else 100.0
    return {
        "metrics": metrics,
        "terms": {"total": total, "kept": total - len(lost),
                  "lost": [t["lemma"] for t in lost],
                  "retention_pct": pct(len(lost)),
                  "retention_with_glossary_pct": pct(len(lost_with_gloss))},
    }


def metrics_dataframe(cmp: Dict) -> pd.DataFrame:
    rows = []
    for k, name in METRIC_NAMES.items():
        m = cmp["metrics"][k]
        rows.append({"Метрика": name, "Исходный текст": m["before"], "Конспект": m["after"],
                     "Δ": m["delta"], "Δ, %": m["delta_pct"]})
    t = cmp["terms"]
    rows.append({"Метрика": "Term Retention Rate, % (без глоссария)", "Исходный текст": 100.0,
                 "Конспект": t["retention_pct"], "Δ": round(t["retention_pct"] - 100, 2), "Δ, %": None})
    rows.append({"Метрика": "Term Retention Rate, % (с глоссарием)", "Исходный текст": 100.0,
                 "Конспект": t["retention_with_glossary_pct"],
                 "Δ": round(t["retention_with_glossary_pct"] - 100, 2), "Δ, %": None})
    return pd.DataFrame(rows)


def export_markdown(source: str, summary: str, glossary: List[Dict], cmp: Dict, meta: Dict) -> str:
    df = metrics_dataframe(cmp)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    body = "\n".join("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |"
                     for r in df.itertuples(index=False))
    gloss = "\n".join(f"- **{g['term']}** — {g['definition']}" for g in glossary) or "_пусто_"
    lost = ", ".join(cmp["terms"]["lost"]) or "нет"
    return (f"# Отчёт: анализ когнитивной сложности\n\n"
            f"- Режим: {meta.get('mode')} · модель: {meta.get('model')} · уровень: {meta.get('level')}\n"
            f"- Потерянные термины: {lost}\n\n"
            f"## Метрики\n\n{head}\n{body}\n\n"
            f"## Исходный текст\n\n{source}\n\n"
            f"## Адаптивный конспект\n\n{summary}\n\n"
            f"## Глоссарий\n\n{gloss}\n")