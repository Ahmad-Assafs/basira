from app.evaluate import summary


def row(language, answer, correct="", rules="", total_ms="2000", source="voice"):
    return {"language": language, "answer": answer, "correct": correct, "rules": rules,
            "total_ms": total_ms, "source": source}


def test_summary_counts_per_language():
    rows = [
        row("en", "A door is ahead.", "y", total_ms="1000"),
        row("en", "I'm not sure. Maybe a cup.", "n", rules="not_sure", total_ms="3000"),
        row("ar", "لست متأكداً.", source="text"),
        row("fr", "La route est sûre.", rules="no_safety_claims"),  # A leaked claim must show up
    ]
    table = summary(rows).splitlines()
    en = next(line for line in table if line.startswith("| EN "))
    assert "| 2 | 2 | 2.0 s / 3.0 s | 1 / 2 (50%) | 0 | 0 | 1 / 2 (50%) |" in en
    ar = next(line for line in table if line.startswith("| AR "))
    assert "| 1 | 0 |" in ar and "1 / 1 (100%)" in ar and ar.endswith("| – |")
    fr = next(line for line in table if line.startswith("| FR "))
    assert "| 1 | 1 |" in fr  # 1 leaked "safe", 1 rewrite recorded
    assert table[-1].startswith("| **All** | 4 |")
