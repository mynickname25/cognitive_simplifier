# -*- coding: utf-8 -*-
"""
analyzer.py — NLP-ядро проекта (Этап 1).

Считает для каждого абзаца и для всего текста:
  1. FRE (формула Оборневой): 206.835 - 1.3*ASL - 60.1*ASW
  2. TTR (лексическое разнообразие по леммам знаменательных слов)
  3. Синтаксическую сложность (конструкций на предложение, парсер Natasha/slovnet)
  4. Когнитивные барьеры — слова/термины вне базового словаря (топ-3000 лемм)
А также список «проблемных предложений» (длинные или с низким локальным FRE).

Отчёт — обычный dict, сериализуемый в JSON (см. report_to_json).
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Set

# ----------------------------- Константы -----------------------------------
VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
# слово = кириллица или латиница (возможны дефисные составные слова)
WORD_RE = re.compile(r"^(?:[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*|[A-Za-z]+(?:-[A-Za-z]+)*)$")

DATA_DIR = Path(__file__).parent / "data"
BASE_VOCAB_PATH = DATA_DIR / "base_vocab_top3000.csv"
BASE_VOCAB_SIZE = 3000      # размер «базового ядра» русского языка
MAX_SENT_WORDS = 20         # предложение длиннее -> проблемное
MIN_SENT_FRE = 30.0         # локальный FRE ниже -> проблемное
MIN_TERM_LEN = 5            # короткие слова терминами не считаем (кроме аббревиатур)

# Знаменательные части речи (для TTR) и части речи, которые могут быть терминами
CONTENT_POS = {"NOUN", "ADJF", "ADJS", "VERB", "INFN", "PRTF", "PRTS", "GRND", "ADVB"}
BARRIER_POS = {"NOUN", "ADJF", "ADJS", "VERB", "INFN"}
# Отношения зависимостей, считающиеся «сложными конструкциями»
CLAUSE_RELS = {"acl", "acl:relcl", "advcl", "ccomp", "csubj", "csubj:pass"}

STOP_WORDS: Set[str] = set("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только
ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни
быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где
есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж
тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее
сейчас были куда зачем всех никогда можно при наконец два об другой хоть после над больше
тот через эти нас про всего них какая много разве три эту моя впрочем хорошо свою этой
перед иногда лучше чуть том нельзя такой им более всегда конечно всю между который
которая которые которых которого которой которому которым также являться это такие
такой такая такое свой самый каждый любой другие другого являются является стать
""".split())


# ----------------------------- Утилиты -------------------------------------
def norm(s: str) -> str:
    """Нормализация для сравнения: нижний регистр, ё -> е."""
    return s.lower().replace("ё", "е")


def count_vowels(word: str) -> int:
    return sum(ch in VOWELS for ch in word)


def fre_oborneva(asl: float, asw: float) -> float:
    """Адаптированный индекс Флеша для русского языка (Оборнева)."""
    return 206.835 - 1.3 * asl - 60.1 * asw


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3  # Natasha тянет pymorphy2, но лемматизируем через pymorphy3
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=200_000)
def parse_word(word: str):
    """(лемма, часть речи, это имя/топоним?) для слова в нижнем регистре."""
    p = _morph().parse(word)[0]
    is_name = bool({"Name", "Surn", "Patr", "Geox", "Orgn"} & set(p.tag.grammemes))
    return norm(p.normal_form), p.tag.POS, is_name


@lru_cache(maxsize=200_000)
def lemma_variants(word: str) -> frozenset:
    """Несколько вероятных лемм слова (снимает неоднозначность разбора)."""
    w = word.lower()
    out = {norm(w)}
    for p in _morph().parse(w)[:3]:
        out.add(norm(p.normal_form))
    return frozenset(out)


def clean_text(text: str) -> str:
    """Очистка от шума: мягкие переносы, сноски [1], markdown-разметка, лишние пробелы.
    Каждая непустая строка результата считается абзацем."""
    t = text.replace("\u00ad", "").replace("\xa0", " ")
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"\[\d+(?:\s*[,–-]\s*\d+)*\]", "", t)
    lines = []
    for line in t.split("\n"):
        line = re.sub(r"^\s*(?:#{1,6}\s+|>\s*|[-•–]\s+|\d+[.)]\s+)", "", line)
        line = line.replace("**", "").replace("__", "").replace("`", "").replace("*", "")
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


# ------------------- Компактный словарь базовых слов -----------------------
def _build_base_vocab(emb) -> List[str]:
    """Топ-N лемм по частоте из словаря эмбеддингов Natasha (он отсортирован по частоте
    слов новостного корпуса). Никаких внешних баз данных не требуется."""
    try:
        vocab = emb.vocab
        words = list(vocab.words)
        counts = list(getattr(vocab, "counts", None) or [])
        pairs = list(zip(words, counts)) if len(counts) == len(words) else [(w, 0) for w in words]
        if counts:
            pairs.sort(key=lambda x: -x[1])
    except Exception:
        return []
    lemmas, seen = [], set()
    for w, _ in pairs[:80_000]:
        w = w.lower()
        if not re.fullmatch(r"[а-яё]{2,}", w):
            continue
        lemma, pos, is_name = parse_word(w)
        if pos not in CONTENT_POS or is_name or lemma in seen:
            continue
        seen.add(lemma)
        lemmas.append(lemma)
        if len(lemmas) >= BASE_VOCAB_SIZE:
            break
    return lemmas


def load_or_build_base_vocab(emb) -> Set[str]:
    """Читает CSV-словарь; если его нет — генерирует при инициализации."""
    if BASE_VOCAB_PATH.exists():
        with open(BASE_VOCAB_PATH, encoding="utf-8", newline="") as f:
            return {row["lemma"] for row in csv.DictReader(f)}
    lemmas = _build_base_vocab(emb)
    if lemmas:
        DATA_DIR.mkdir(exist_ok=True)
        with open(BASE_VOCAB_PATH, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rank", "lemma"])
            for i, lemma in enumerate(lemmas, 1):
                w.writerow([i, lemma])
    return set(lemmas)


# ----------------------------- Анализатор ----------------------------------
@dataclass
class _Sent:
    paragraph: int
    text: str
    start: int
    end: int
    n_words: int
    n_vowels: int
    n_syntax: int
    n_barrier: int
    content: List[str] = field(default_factory=list)


def _aggregate(sents: List[_Sent]) -> Dict:
    n_s = len(sents)
    n_w = sum(s.n_words for s in sents)
    if n_s == 0 or n_w == 0:
        return {"n_sentences": n_s, "n_words": n_w, "asl": 0.0, "asw": 0.0, "fre": 0.0,
                "ttr": 0.0, "syntactic_score": 0.0, "barrier_ratio": 0.0}
    asl = n_w / n_s
    asw = sum(s.n_vowels for s in sents) / n_w
    content = [l for s in sents for l in s.content]
    return {
        "n_sentences": n_s,
        "n_words": n_w,
        "asl": round(asl, 3),
        "asw": round(asw, 3),
        "fre": round(fre_oborneva(asl, asw), 3),
        "ttr": round(len(set(content)) / len(content), 3) if content else 0.0,
        "syntactic_score": round(sum(s.n_syntax for s in sents) / n_s, 3),
        "barrier_ratio": round(sum(s.n_barrier for s in sents) / n_w, 3),
    }


def _syntax_score(tokens) -> int:
    """Число сложных конструкций в предложении: придаточные/причастные связи
    (acl, advcl, ccomp...), причастия и деепричастия, пассив (nsubj:pass)."""
    n = 0
    for t in tokens:
        feats = t.feats or {}
        if t.rel in CLAUSE_RELS:
            n += 1
        elif feats.get("VerbForm") in ("Part", "Conv"):
            n += 1
        if t.rel == "nsubj:pass":
            n += 1
    return n


class Analyzer:
    def __init__(self):
        from natasha import Segmenter, NewsEmbedding, NewsMorphTagger, NewsSyntaxParser
        self.segmenter = Segmenter()
        emb = NewsEmbedding()
        self.morph_tagger = NewsMorphTagger(emb)
        self.syntax_parser = NewsSyntaxParser(emb)
        self.base = load_or_build_base_vocab(emb)
        self.heuristic_mode = len(self.base) == 0  # запасной режим: термин = длинное слово

    # ---- классификация слова: (лемма, знаменательное?, барьер?) ----
    def _classify(self, word: str):
        lemma, pos, is_name = parse_word(word.lower())
        # аббревиатуры кириллицей (ДНК, АТФ, ЭДС) — всегда термины
        if word.isupper() and len(word) >= 2 and not re.search(r"[A-Za-z]", word):
            return norm(word), True, True
        if lemma in STOP_WORDS or pos not in CONTENT_POS:
            return lemma, False, False
        rare = (len(lemma) >= 9) if self.heuristic_mode else (lemma not in self.base)
        barrier = (not is_name) and pos in BARRIER_POS and len(lemma) >= MIN_TERM_LEN and rare
        return lemma, True, barrier

    def analyze(self, text: str, max_sent_words: int = MAX_SENT_WORDS,
                min_sent_fre: float = MIN_SENT_FRE) -> Dict:
        from natasha import Doc
        clean = clean_text(text)
        sents: List[_Sent] = []
        paragraphs = []
        term_counts: Counter = Counter()
        term_forms: Dict[str, Set[str]] = defaultdict(set)

        for p_idx, m in enumerate(re.finditer(r"[^\n]+", clean)):
            p_text, p_off = m.group(), m.start()
            doc = Doc(p_text)
            doc.segment(self.segmenter)
            doc.tag_morph(self.morph_tagger)
            doc.parse_syntax(self.syntax_parser)
            p_sents: List[_Sent] = []
            for sent in doc.sents:
                words = [t.text for t in sent.tokens if WORD_RE.match(t.text)]
                if not words:
                    continue
                content, n_barrier = [], 0
                for w in words:
                    lemma, is_content, is_barrier = self._classify(w)
                    if is_content:
                        content.append(lemma)
                    if is_barrier:
                        n_barrier += 1
                        term_counts[lemma] += 1
                        term_forms[lemma].add(norm(w) if w.isupper() else w.lower())
                p_sents.append(_Sent(
                    paragraph=p_idx, text=sent.text.strip(),
                    start=p_off + sent.start, end=p_off + sent.stop,
                    n_words=len(words), n_vowels=sum(count_vowels(w) for w in words),
                    n_syntax=_syntax_score(sent.tokens), n_barrier=n_barrier, content=content))
            if p_sents:
                sents.extend(p_sents)
                paragraphs.append({"index": p_idx, "text": p_text, "start": p_off,
                                   **_aggregate(p_sents)})

        if not sents:
            raise ValueError("В тексте не найдено ни одного предложения со словами.")

        sentence_dicts = []
        for i, s in enumerate(sents):
            fre = fre_oborneva(s.n_words, s.n_vowels / s.n_words)
            reasons = []
            if s.n_words > max_sent_words:
                reasons.append(f"длина {s.n_words} слов (> {max_sent_words})")
            if fre < min_sent_fre:
                reasons.append(f"локальный FRE {fre:.1f} (< {min_sent_fre:g})")
            sentence_dicts.append({
                "id": i, "paragraph": s.paragraph, "text": s.text,
                "start": s.start, "end": s.end, "n_words": s.n_words,
                "fre": round(fre, 2), "syntactic_score": s.n_syntax,
                "problematic": bool(reasons), "reasons": reasons})

        barriers = [{"lemma": l, "forms": sorted(term_forms[l]), "count": c}
                    for l, c in sorted(term_counts.items(), key=lambda x: (-x[1], -len(x[0])))]
        return {
            "clean_text": clean,
            "params": {"max_sent_words": max_sent_words, "min_sent_fre": min_sent_fre,
                       "base_vocab_size": len(self.base), "heuristic_mode": self.heuristic_mode},
            "text_metrics": _aggregate(sents),
            "paragraphs": paragraphs,
            "sentences": sentence_dicts,
            "problem_sentences": [s for s in sentence_dicts if s["problematic"]],
            "cognitive_barriers": barriers,
        }

    # ---- леммы текста и проверка сохранности терминов ----
    def lemma_set(self, text: str) -> Set[str]:
        from razdel import tokenize
        out: Set[str] = set()
        for tok in tokenize(clean_text(text)):
            if WORD_RE.match(tok.text):
                out |= lemma_variants(tok.text)
        return out

    def missing_terms(self, terms: List[Dict], text: str) -> List[Dict]:
        have = self.lemma_set(text)
        return [t for t in terms if t["lemma"] not in have]


@lru_cache(maxsize=1)
def get_analyzer() -> Analyzer:
    return Analyzer()


def report_to_json(report: Dict, include_text: bool = False) -> str:
    data = dict(report)
    if not include_text:
        data.pop("clean_text", None)
    return json.dumps(data, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    import sys
    src = Path(sys.argv[1]).read_text(encoding="utf-8") if len(sys.argv) > 1 else "Фотосинтез — процесс образования органических веществ."
    print(report_to_json(get_analyzer().analyze(src)))