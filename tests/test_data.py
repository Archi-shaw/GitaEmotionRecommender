import csv
import json
import shutil

import numpy as np
import pytest

from src.config import SETTINGS
from src.data.loader import DataError, build_corpus, load_corpus, read_csv_rows, save_corpus
from src.data.preprocessing import clean_sanskrit, gloss_english, transliteration_key
from src.data.validator import ValidationReport, validate_corpus, validate_embeddings, validate_raw_csv
from src.retrieval.embeddings import EmbeddingError, load_index

CSV_HEADER = ["chapter_number", "verse_number", "text", "transliteration", "word_meanings"]


def _write_csv(path, rows, header=CSV_HEADER):
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def raw_pair(tmp_path):
    rows = [
        {"chapter_number": 1, "verse_number": 1, "text": "धर्मक्षेत्रे।।1.1।।", "transliteration": "dharma-kṣhetre kuru-kṣhetre samavetā yuyutsavaḥ",
         "word_meanings": "dharma-kṣhetre—the land of dharma; yuyutsavaḥ—desiring to fight"},
        # verse 1.2 in the CSV corresponds to entry "1.3" in the translation file (numbering shift)
        {"chapter_number": 1, "verse_number": 2, "text": "दृष्ट्वा", "transliteration": "dṛiṣhṭvā tu pāṇḍavānīkaṁ vyūḍhaṁ duryodhanas tadā",
         "word_meanings": "dṛiṣhṭvā—on observing; tu—but"},
        {"chapter_number": 1, "verse_number": 3, "text": "अन्य", "transliteration": "completely different words here nothing alike",
         "word_meanings": "anya—other; mitra—friend"},
    ]
    trans = [
        {"verse_id": "1.1", "chapter": 1, "verse": 1, "sanskrit": "dharma-kṣetre kuru-kṣetre samavetā yuyutsavaḥ",
         "translation": "Translation one.", "purport": "Purport one."},
        {"verse_id": "1.3", "chapter": 1, "verse": 3, "sanskrit": "dṛṣṭvā tu pāṇḍavānīkaṁ vyūḍhaṁ duryodhanas tadā",
         "translation": "Translation of the second verse.", "purport": ""},
    ]
    csv_path, json_path = tmp_path / "v.csv", tmp_path / "t.json"
    _write_csv(csv_path, rows)
    json_path.write_text(json.dumps(trans), encoding="utf-8")
    return csv_path, json_path


def test_alignment_uses_transliteration_not_numbering(raw_pair):
    verses = build_corpus(*raw_pair)
    by_id = {v.verse_id: v for v in verses}
    assert by_id["1.1"].translation == "Translation one."
    assert by_id["1.2"].translation == "Translation of the second verse."  # shifted numbering handled
    assert by_id["1.2"].translation_ref == "1.3"
    assert by_id["1.3"].translation == ""  # below threshold: no fabricated translation
    assert by_id["1.3"].retrieval_text_source == "word_meanings"
    assert by_id["1.3"].retrieval_text == "other, friend"


def test_sanskrit_and_identifiers_preserved(raw_pair):
    v = build_corpus(*raw_pair)[0]
    assert (v.chapter, v.verse, v.verse_id) == (1, 1, "1.1")
    assert v.sanskrit == "धर्मक्षेत्रे"  # verse marker removed, Devanagari intact


def test_missing_columns_raise(tmp_path):
    p = tmp_path / "bad.csv"
    _write_csv(p, [{"chapter_number": 1, "verse_number": 1}], header=["chapter_number", "verse_number"])
    with pytest.raises(DataError, match="missing required columns"):
        read_csv_rows(p)


def test_invalid_path_raises(tmp_path):
    with pytest.raises(DataError, match="not found"):
        read_csv_rows(tmp_path / "nope.csv")


def test_invalid_identifier_raises(tmp_path, raw_pair):
    p = tmp_path / "badid.csv"
    _write_csv(p, [{"chapter_number": "x", "verse_number": 1, "text": "a", "transliteration": "a", "word_meanings": "a—b"}])
    with pytest.raises(DataError, match="Invalid chapter/verse"):
        build_corpus(p, raw_pair[1])


def test_duplicate_verses_are_dropped(tmp_path, raw_pair):
    rows = list(csv.DictReader(raw_pair[0].open(encoding="utf-8")))
    p = tmp_path / "dup.csv"
    _write_csv(p, rows + [rows[0]])
    ids = [v.verse_id for v in build_corpus(p, raw_pair[1])]
    assert len(ids) == len(set(ids)) == 3


def test_missing_translation_file_is_tolerated(raw_pair, tmp_path):
    verses = build_corpus(raw_pair[0], tmp_path / "missing.json")
    assert all(not v.has_translation for v in verses)


def test_save_and_load_roundtrip(tmp_path, raw_pair):
    verses = build_corpus(*raw_pair)
    p = save_corpus(verses, tmp_path / "c.jsonl")
    assert [v.to_dict() for v in load_corpus(p)] == [v.to_dict() for v in verses]
    with pytest.raises(DataError):
        load_corpus(tmp_path / "absent.jsonl", rebuild_if_missing=False)


def test_preprocessing_helpers():
    assert transliteration_key("kṣhetre uvācha") == transliteration_key("kṣetre uvāca")
    assert gloss_english("a—one; b—two\n") == "one, two"
    assert clean_sanskrit("line one\n\nline two।।2.47।।\n ") == "line one\nline two"
    assert clean_sanskrit("first half।second half") == "first half।\nsecond half"


# ----------------------------------------------------------------- real data
def test_real_raw_csv_is_valid():
    report = ValidationReport()
    rows = validate_raw_csv(SETTINGS.paths.raw_csv, report)
    assert len(rows) == 701
    assert report.ok, report.as_markdown()


def test_real_corpus_and_embeddings_are_aligned():
    verses = load_corpus()
    report = ValidationReport()
    validate_corpus(verses, report)
    emb = load_index(verses)
    meta = json.loads(SETTINGS.paths.embeddings_meta.read_text())
    validate_embeddings(emb, meta, verses, report)
    assert report.ok, report.as_markdown()
    assert len(verses) == 701 and emb.shape == (701, 384)


def test_embedding_mismatches_are_detected(tmp_path):
    verses = load_corpus()
    emb = np.load(SETTINGS.paths.embeddings)
    meta = json.loads(SETTINGS.paths.embeddings_meta.read_text())
    e_path, m_path = tmp_path / "e.npy", tmp_path / "m.json"

    np.save(e_path, emb[:-1])
    shutil.copy(SETTINGS.paths.embeddings_meta, m_path)
    with pytest.raises(EmbeddingError, match="do not match corpus size"):
        load_index(verses, e_path, m_path)

    np.save(e_path, emb[:, :100])
    with pytest.raises(EmbeddingError, match="dimension"):
        load_index(verses, e_path, m_path)

    np.save(e_path, emb)
    bad = dict(meta, verse_ids=list(reversed(meta["verse_ids"])))
    m_path.write_text(json.dumps(bad))
    with pytest.raises(EmbeddingError, match="order"):
        load_index(verses, e_path, m_path)

    m_path.write_text(json.dumps(dict(meta, corpus_sha256="0" * 64)))
    with pytest.raises(EmbeddingError, match="changed"):
        load_index(verses, e_path, m_path)

    with pytest.raises(EmbeddingError, match="not found"):
        load_index(verses, tmp_path / "missing.npy", m_path)


def test_legacy_embeddings_still_present_and_unchanged_shape():
    legacy = np.load(SETTINGS.paths.legacy_embeddings)
    assert legacy.shape == (701, 384)
