# -*- coding: utf-8 -*-
"""
simplifier.py — управляемая адаптация (Этап 2).
Берёт исходный текст + JSON-отчёт analyzer.py, строит динамический системный промпт
и обращается к локальной Ollama (REST API). Если Ollama недоступна — понятное
сообщение и правиловый демо-режим (graceful fallback).
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import requests

from analyzer import clean_text, get_analyzer

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:3b"
SEED = 42  # фиксированный seed + низкая температура = воспроизводимость эксперимента

LEVELS: Dict[str, Dict] = {
    "Максимально просто": {
        "title": "Базовый уровень, 7–8 класс",
        "max_words": 12,
        "instruction": ("Объясни так, как для ученика 7–8 класса: самые простые слова и очень "
                        "короткие предложения. Структура: короткий заголовок (строка с '##'), "
                        "затем маркированные пункты по смыслу исходных абзацев."),
    },
    "Учебный конспект с терминами": {
        "title": "Учебный конспект с терминами, 9–11 класс",
        "max_words": 16,
        "instruction": ("Сделай структурированный учебный конспект: заголовок ('##'), разделы "
                        "с подзаголовками ('###'), в каждом разделе — маркированные тезисы. "
                        "Ключевые термины выделяй **жирным** при первом упоминании."),
    },
    "Краткая выжимка для повторения": {
        "title": "Краткая выжимка для повторения",
        "max_words": 14,
        "instruction": ("Сделай краткую выжимку: первая строка — «Главная идея: …», затем 5–8 "
                        "маркированных тезисов, каждый — одно короткое предложение."),
    },
}

DELIM_SUMMARY = "===КОНСПЕКТ==="
DELIM_GLOSSARY = "===ГЛОССАРИЙ==="


class OllamaError(RuntimeError):
    """Понятная пользователю ошибка взаимодействия с Ollama."""


# ----------------------------- Ollama API ----------------------------------
def list_models(url: str = OLLAMA_URL, timeout: float = 2.0) -> List[str]:
    """Список установленных моделей; пустой список, если Ollama недоступна."""
    try:
        r = requests.get(f"{url}/api/tags", timeout=timeout)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


def ollama_generate(prompt: str, system: str, model: str = DEFAULT_MODEL, url: str = OLLAMA_URL,
                    temperature: float = 0.2, num_ctx: int = 4096, num_predict: int = 1800,
                    timeout: int = 600) -> str:
    payload = {"model": model, "prompt": prompt, "system": system, "stream": False,
               "options": {"temperature": temperature, "num_ctx": num_ctx,
                           "num_predict": num_predict, "seed": SEED}}
    try:
        r = requests.post(f"{url}/api/generate", json=payload, timeout=timeout)
    except requests.exceptions.ConnectionError:
        raise OllamaError("Ollama не запущена. Запустите её командой `ollama serve` "
                          "(или откройте приложение Ollama) и повторите. "
                          "Пока показан демо-режим без нейросети.")
    except requests.exceptions.Timeout:
        raise OllamaError("Ollama не ответила за отведённое время. Попробуйте более короткий текст.")
    if r.status_code == 404:
        raise OllamaError(f"Модель «{model}» не найдена. Выполните: `ollama pull {model}`.")
    if r.status_code != 200:
        raise OllamaError(f"Ollama вернула ошибку {r.status_code}: {r.text[:200]}")
    return r.json().get("response", "").strip()


# ----------------------------- Промпты -------------------------------------
def build_system_prompt(level: str, terms: List[Dict], problems: List[Dict]) -> str:
    """Динамический системный промпт: уровень + термины + проблемные предложения."""
    cfg = LEVELS[level]
    term_lines = []
    for t in terms:
        forms = ", ".join(t["forms"][:3])
        term_lines.append(f"- {t['lemma']} (в тексте: {forms})")
    terms_block = "\n".join(term_lines) or "- (список пуст)"
    prob_block = "\n".join(f"{i}. {s['text']}" for i, s in enumerate(problems, 1)) \
        or "(явных проблемных предложений нет — всё равно держи предложения короткими)"
    return f"""Ты — опытный методист и редактор школьных учебников. Превращаешь сложный фрагмент \
учебника в понятный структурированный конспект.

УРОВЕНЬ: {cfg['title']}
{cfg['instruction']}

ЖЁСТКИЕ ПРАВИЛА
1. Пиши только по-русски. Никаких китайских и английских слов (кроме обозначений вроде CO2).
2. Используй только факты из исходного текста. Ничего не выдумывай и не добавляй.
3. Каждое предложение — не длиннее {cfg['max_words']} слов, одна мысль на предложение.
4. Обязательно разбей на несколько коротких предложений эти сложные предложения исходника:
{prob_block}
5. КРИТИЧЕСКИ ВАЖНО. Сохрани ВСЕ ключевые термины из списка. Можно менять падеж и число, \
но нельзя заменять термин синонимом, пропускать или переводить:
{terms_block}
6. В конце дай мини-глоссарий: для КАЖДОГО термина из списка одно простое пояснение \
(до 15 слов), не используя сам термин в пояснении.

ФОРМАТ ОТВЕТА (строго, без текста до и после):
{DELIM_SUMMARY}
(конспект в Markdown)
{DELIM_GLOSSARY}
- термин — простое пояснение
"""


def parse_response(raw: str) -> Tuple[str, List[Dict]]:
    """Разбор ответа модели на конспект и глоссарий (устойчив к сбоям формата)."""
    summary_raw, gloss_raw = raw, ""
    m = re.search(r"={2,}\s*КОНСПЕКТ\s*={2,}(.*?)(?:={2,}\s*ГЛОССАРИЙ\s*={2,}(.*))?$",
                  raw, re.S | re.I)
    if m:
        summary_raw, gloss_raw = m.group(1), (m.group(2) or "")
    else:
        h = re.search(r"(?im)^[#*\s]*глоссарий[*:\s]*$", raw)
        if h:
            summary_raw, gloss_raw = raw[:h.start()], raw[h.end():]
    if m and not gloss_raw:
        h = re.search(r"(?im)^[#*\s]*глоссарий[*:\s]*$", summary_raw)
        if h:
            summary_raw, gloss_raw = summary_raw[:h.start()], summary_raw[h.end():]
    glossary = []
    for line in gloss_raw.splitlines():
        mm = re.match(r"^[\-*•\d.)\s]*\**(.+?)\**\s*(?:\s[—–-]\s|:\s)\s*(.+)$", line.strip())
        if mm:
            glossary.append({"term": mm.group(1).strip(" *"), "definition": mm.group(2).strip()})
    return summary_raw.strip(), glossary


def split_chunks(text: str, max_chars: int = 2200) -> List[str]:
    """Делит текст по абзацам на куски, помещающиеся в контекст маленькой модели."""
    chunks, cur = [], ""
    for line in text.split("\n"):
        if cur and len(cur) + len(line) + 1 > max_chars:
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n{line}" if cur else line
    if cur:
        chunks.append(cur)
    return chunks


# ------------------------- Режим без нейросети -----------------------------
_SPLIT_RE = re.compile(
    r",\s+(?=(?:который|которая|которое|которые|которого|которой|которых|что|а также|но|"
    r"причём|причем|при этом|поскольку|потому что|так как|если|когда|чтобы|благодаря|вследствие)\b)",
    re.I)


def _split_sentence(text: str, limit: int = 14) -> List[str]:
    if len(text.split()) <= limit:
        return [text]
    parts = []
    for p in _SPLIT_RE.split(text):
        p = p.strip().rstrip(".;:,")
        if p:
            parts.append(p[0].upper() + p[1:] + ".")
    return parts or [text]


def rule_based_simplify(report: Dict) -> Dict:
    """Демо-режим: эвристическое деление длинных предложений по союзам."""
    lines = ["## Конспект (демо-режим: правила без нейросети)"]
    by_par = defaultdict(list)
    for s in report["sentences"]:
        by_par[s["paragraph"]].append(s)
    for p in sorted(by_par):
        for s in by_par[p]:
            for part in _split_sentence(s["text"]):
                lines.append(f"- {part}")
    glossary = [{"term": t["lemma"], "definition": "пояснение формирует LLM — запустите Ollama"}
                for t in report["cognitive_barriers"]]
    return {"summary": "\n".join(lines), "glossary": glossary, "raw": "",
            "mode": "fallback", "model": None, "warnings": []}


# ----------------------------- Основная функция ----------------------------
def _simplify_llm(report: Dict, level: str, model: str, url: str, analyzer, max_repairs: int) -> Dict:
    clean = report.get("clean_text", "")
    all_terms = report["cognitive_barriers"]
    summaries, raws, glossary, seen = [], [], [], set()
    for chunk in split_chunks(clean):
        low = chunk.lower()
        terms = [t for t in all_terms if any(f in low for f in t["forms"])]
        problems = [s for s in report["problem_sentences"] if s["text"] in chunk][:8]
        system = build_system_prompt(level, terms, problems)
        raw = ollama_generate(f"ИСХОДНЫЙ ТЕКСТ:\n{chunk}\n\nОтветь строго в заданном формате.",
                              system, model, url)
        summary, gloss = parse_response(raw)
        # Автодоработка: возвращаем в конспект пропущенные термины
        for _ in range(max_repairs):
            missing = analyzer.missing_terms(terms, summary)
            if not missing:
                break
            names = ", ".join(t["lemma"] for t in missing)
            raw2 = ollama_generate(
                f"ИСХОДНЫЙ ТЕКСТ:\n{chunk}\n\nТВОЙ ПРЕДЫДУЩИЙ КОНСПЕКТ:\n{summary}\n\n"
                f"В конспекте пропущены обязательные термины: {names}. Перепиши конспект целиком "
                f"и обязательно включи их все. Ответь в том же формате.", system, model, url)
            s2, g2 = parse_response(raw2)
            if s2 and len(analyzer.missing_terms(terms, s2)) < len(missing):
                summary, gloss, raw = s2, (g2 or gloss), raw2
            else:
                break
        summaries.append(summary)
        raws.append(raw)
        for g in gloss:
            key = g["term"].lower()
            if key not in seen:
                seen.add(key)
                glossary.append(g)
    return {"summary": "\n\n".join(summaries), "glossary": glossary, "raw": "\n\n".join(raws),
            "mode": "llm", "model": model, "warnings": []}


def simplify(text: str, report: Dict, level: str = "Учебный конспект с терминами",
             model: str = DEFAULT_MODEL, url: str = OLLAMA_URL, analyzer=None,
             max_repairs: int = 1, force_fallback: bool = False) -> Dict:
    """Возвращает {'summary','glossary','raw','mode','model','warnings'}."""
    analyzer = analyzer or get_analyzer()
    if "clean_text" not in report:
        report = dict(report, clean_text=clean_text(text))
    if force_fallback:
        return rule_based_simplify(report)
    try:
        return _simplify_llm(report, level, model, url, analyzer, max_repairs)
    except OllamaError as e:
        res = rule_based_simplify(report)
        res["warnings"].append(str(e))
        return res