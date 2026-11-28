# Data provenance

The original commit did not document where the data came from. This page records what could be determined from the files themselves. Where something could not be verified, it says so.

## Files

| File | Content | Origin (as far as can be determined) | License |
|---|---|---|---|
| `data/raw/gita_dataset.csv` | 701 verses: Devanagari `text`, `transliteration`, `word_meanings`, plus a `full_text` column (`"Chapter X Verse Y: " + Devanagari`). No English translation. | The schema (`chapter_id`, `externalId`, `verse_order`, …) matches the open-source *gita/gita* project's `verse.json`. The transliteration and word-meaning style matches Swami Mukundananda's *Bhagavad Gita: The Song of God* (holy-bhagavad-gita.org). | **Not verified.** The code repository's license may not cover the underlying text. |
| `data/raw/gita.json` | The same 701 verses with a lower-cased `clean_text` copy of the word meanings | Derived from the CSV | Same as above. Not used by the app (redundant). |
| `data/raw/gita_full.json` | 627 entries with IAST Sanskrit, synonyms, English **translation** and **purport** | The text is recognisably *Bhagavad-gītā As It Is* by A.C. Bhaktivedanta Swami Prabhupāda | © The Bhaktivedanta Book Trust. Used here for an educational, non-commercial portfolio project. **Check permissions before any public or commercial deployment.** |
| `data/embeddings/gita_embeddings.npy` | Original app's 701×384 MiniLM vectors | Verified to be embeddings of the CSV `full_text` column, in CSV row order (cosine similarity 1.0 on re-encoding) | Derived data |
| `assets/bg.jpg` | Cover image of the *Bhagavad-gītā As It Is* edition | Third-party artwork | Not used by the app. Not licensed for redistribution as far as can be determined. Consider removing it. |

## Processing (`scripts/build_corpus.py` → `data/processed/verses.jsonl`)

1. **Row repair.** Two CSV rows are malformed and are fixed in `src/data/loader.py::repair_row`. Each fix is recorded in the verse's `data_notes` field.
   - 10.33: a stray Devanagari fragment in `transliteration` was removed.
   - 11.19: the transliteration sat in the `word_meanings` column and was moved. Word meanings are unavailable for this verse.
2. **Verified alignment.** The two sources number verses differently: chapter 1 is shifted by one verse after 1.36, and some verses are merged or missing. Translations are therefore attached by content, not by number. Each CSV verse is matched to the most similar transliteration in the same chapter of `gita_full.json`, after a scheme-insensitive normalisation. The match is accepted only if the similarity is at least 0.70, and no translation is attached to two verses.
   Result: **620 / 701** verses have a verified translation. Nine of them come from a differently numbered entry (1.37–1.47).
3. **Retrieval text.** Each verse is embedded on its verified translation if it has one. Otherwise its English word-meaning glosses are used (81 verses).
4. **Display normalisation.** The `।।1.1।।` markers are removed, and a line break is inserted after a half-verse danda where the source had none. Only whitespace changes.

The stable identifier is `verse_id = "<chapter>.<verse>"` in the CSV numbering. Embeddings are stored together with that id list and a SHA-256 of the corpus text, so a misaligned index is rejected at load time.

## Curated and evaluation data (created in this project)

| File | What | Status |
|---|---|---|
| `data/curated/emotion_verse_map.csv` | 18 emotion→verse suggestions with justifications | `draft`. Affects ranking only once a human sets `review_status=reviewed`. |
| `data/eval/retrieval_qrels.json` | 24 queries with graded relevant verses | AI-assisted draft, checked against the dataset text, not expert-reviewed |
| `data/eval/emotion_checkins.csv` | 56 short labelled check-ins | Written for this project, AI-assisted. Small sanity set, not a benchmark. |
| GoEmotions test split | 5,427 Reddit comments (downloaded at evaluation time, not committed) | `google-research-datasets/go_emotions`, Apache-2.0 |
