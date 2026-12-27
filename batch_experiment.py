# -*- coding: utf-8 -*-
"""
batch_experiment.py — научный эксперимент: прогон папки с .txt файлами.
Пример:  python batch_experiment.py --input sample_texts --out experiment_results
Результат: results.csv, results.xlsx, summary_stats.csv, conspects/*.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from analyzer import get_analyzer
from metrics import analyze_summary, compare
from simplifier import DEFAULT_MODEL, LEVELS, OLLAMA_URL, simplify


def main() -> None:
    ap = argparse.ArgumentParser(description="Пакетный эксперимент по упрощению текстов")
    ap.add_argument("--input", default="sample_texts", help="папка с .txt файлами")
    ap.add_argument("--out", default="experiment_results", help="папка для результатов")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--url", default=OLLAMA_URL)
    ap.add_argument("--level", default="Учебный конспект с терминами", choices=list(LEVELS))
    ap.add_argument("--no-llm", action="store_true", help="только правиловый демо-режим")
    args = ap.parse_args()

    files = sorted(Path(args.input).glob("*.txt"))
    if not files:
        raise SystemExit(f"В папке {args.input} нет .txt файлов.")
    out = Path(args.out)
    (out / "conspects").mkdir(parents=True, exist_ok=True)
    analyzer = get_analyzer()

    rows = []
    for f in files:
        text = f.read_text(encoding="utf-8")
        print(f"→ {f.name}")
        try:
            before = analyzer.analyze(text)
            res = simplify(text, before, level=args.level, model=args.model, url=args.url,
                           analyzer=analyzer, force_fallback=args.no_llm)
            for w in res["warnings"]:
                print("  ! ", w)
            after = analyze_summary(analyzer, res["summary"])
            cmp = compare(before, after, before["cognitive_barriers"], analyzer,
                          res["summary"], res["glossary"])
        except Exception as e:  # один сбойный файл не должен ронять весь эксперимент
            print(f"  ✗ пропущен: {e}")
            continue
        m, t = cmp["metrics"], cmp["terms"]
        rows.append({
            "file": f.name, "mode": res["mode"], "model": res["model"], "level": args.level,
            "words_before": before["text_metrics"]["n_words"],
            "words_after": after["text_metrics"]["n_words"],
            "fre_before": m["fre"]["before"], "fre_after": m["fre"]["after"],
            "fre_delta_pct": m["fre"]["delta_pct"],
            "asl_before": m["asl"]["before"], "asl_after": m["asl"]["after"],
            "asl_delta": m["asl"]["delta"],
            "syntax_before": m["syntactic_score"]["before"],
            "syntax_after": m["syntactic_score"]["after"],
            "ttr_before": m["ttr"]["before"], "ttr_after": m["ttr"]["after"],
            "terms_total": t["total"], "terms_kept": t["kept"],
            "term_retention_pct": t["retention_pct"],
            "term_retention_with_glossary_pct": t["retention_with_glossary_pct"],
            "lost_terms": "; ".join(t["lost"]),
        })
        gl = "\n".join(f"- **{g['term']}** — {g['definition']}" for g in res["glossary"])
        (out / "conspects" / f"{f.stem}.md").write_text(
            f"{res['summary']}\n\n## Глоссарий\n\n{gl}\n", encoding="utf-8")

    if not rows:
        raise SystemExit("Не удалось обработать ни одного файла.")
    df = pd.DataFrame(rows)
    stats = df.select_dtypes("number").agg(["mean", "std", "min", "max"]).round(3)
    df.to_csv(out / "results.csv", index=False, encoding="utf-8-sig")  # utf-8-sig: Excel откроет без «кракозябр»
    stats.to_csv(out / "summary_stats.csv", encoding="utf-8-sig")
    try:
        with pd.ExcelWriter(out / "results.xlsx") as xw:
            df.to_excel(xw, sheet_name="results", index=False)
            stats.to_excel(xw, sheet_name="summary")
    except ImportError:
        print("openpyxl не установлен — .xlsx пропущен (есть .csv).")

    print("\n=== Результаты ===")
    print(df[["file", "fre_before", "fre_after", "asl_before", "asl_after",
              "term_retention_pct"]].to_string(index=False))
    print("\n=== Среднее по выборке ===")
    print(stats.loc["mean"][["fre_before", "fre_after", "asl_before", "asl_after",
                             "term_retention_pct"]].to_string())
    print(f"\nФайлы сохранены в: {out.resolve()}")


if __name__ == "__main__":
    main()