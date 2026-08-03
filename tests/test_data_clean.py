"""Data-cleaning tests -- no LLM/API key required."""
import pandas as pd

from data_prep.clean_data import backfill_text


def test_backfill_text_uses_available_fields():
    row = pd.Series(
        {
            "Shloka": "some sanskrit",
            "Transliteration": "some transliteration",
            "EngMeaning": "some meaning",
            "WordMeaning": "word by word",
        }
    )
    text = backfill_text(row)
    assert "some meaning" in text
    assert "word by word" in text
    assert len(text) > 0


def test_cleaned_dataset_has_no_empty_documents():
    df = pd.read_csv("data/gita_clean.csv", encoding="utf-8")
    assert len(df) == 701
    assert df["text"].isna().sum() == 0
    assert (df["text"].str.len() > 0).all()


def test_cleaned_dataset_has_no_duplicate_verses():
    df = pd.read_csv("data/gita_clean.csv", encoding="utf-8")
    assert df.duplicated(subset=["Chapter", "Verse"]).sum() == 0
