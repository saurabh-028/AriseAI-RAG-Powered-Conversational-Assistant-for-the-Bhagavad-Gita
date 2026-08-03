"""Clean Final_cleaned_data.csv into data/gita_clean.csv.

Final_cleaned_data.csv is the canonical merged dataset from the original
project (Bhagwad_Gita.csv + commentaries.csv, joined via merge.ipynb). Its
raw commentary source (commentaries.csv) has irrecoverable mojibake in
diacritic characters, but Final_cleaned_data.csv already carries a
transliterated, clean version of that text -- so it is used as the input
here rather than re-merging from the corrupted raw commentary file.

This script only fixes row-level data quality issues: rows with a missing
`full_context` (13 rows, verified empty rather than merely short) are
backfilled from EngMeaning/WordMeaning so no retrieval document is empty,
and duplicate (Chapter, Verse) rows are dropped.
"""
import logging

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

SOURCE = "Final_cleaned_data.csv"
OUTPUT = "data/gita_clean.csv"


def backfill_text(row: pd.Series) -> str:
    return (
        f"Sanskrit: {row['Shloka']}\n"
        f"Transliteration: {row['Transliteration']}\n"
        f"Meaning: {row['EngMeaning']}\n"
        f"Word meaning: {row['WordMeaning']}"
    )


def main() -> None:
    df = pd.read_csv(SOURCE, encoding="utf-8")
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    before = len(df)

    dupes = df.duplicated(subset=["Chapter", "Verse"]).sum()
    if dupes:
        log.warning("Dropping %d duplicate (chapter, verse) rows", dupes)
        df = df.drop_duplicates(subset=["Chapter", "Verse"], keep="first")

    missing = df["full_context"].isna()
    log.info("Backfilling %d rows with missing full_context from EngMeaning/WordMeaning", missing.sum())
    for idx in df[missing].index:
        row = df.loc[idx]
        log.info("  backfilled Chapter %s Verse %s (commentary was missing in source)", row["Chapter"], row["Verse"])
        df.loc[idx, "full_context"] = backfill_text(row)

    df["text"] = df.apply(
        lambda r: f"Bhagavad Gita {r['Chapter']}.{r['Verse']}\n\n{r['full_context']}".strip(),
        axis=1,
    )

    assert df["text"].str.len().min() > 0, "found an empty retrieval document after backfill"
    assert df.duplicated(subset=["Chapter", "Verse"]).sum() == 0, "duplicate (chapter, verse) rows remain"

    keep_cols = ["Chapter", "Verse", "Shloka", "Transliteration", "EngMeaning", "WordMeaning", "text"]
    out = df[keep_cols]
    out.to_csv(OUTPUT, index=False, encoding="utf-8")
    log.info("Wrote %d rows (from %d source rows) to %s", len(out), before, OUTPUT)


if __name__ == "__main__":
    main()
