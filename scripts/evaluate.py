"""Reproducible evaluation of emotion classification and verse retrieval.

    python scripts/evaluate.py retrieval      # retrieval experiments on data/eval/retrieval_qrels.json
    python scripts/evaluate.py checkins       # emotion models on data/eval/emotion_checkins.csv
    python scripts/evaluate.py goemotions     # emotion models on the GoEmotions test split (downloads ~0.4 MB)
    python scripts/evaluate.py all

Outputs are written to results/.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import SETTINGS  # noqa: E402
from src.data.loader import load_corpus  # noqa: E402
from src.emotion.classifier import EmotionClassifier  # noqa: E402
from src.emotion.fallback import keyword_scores  # noqa: E402
from src.emotion.taxonomy import APP_EMOTIONS, GOEMOTIONS_TO_APP, MODEL_SUPPORTED, map_goemotions  # noqa: E402
from src.evaluation import (  # noqa: E402
    classification_report,
    confusion_matrix,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.retrieval.embeddings import load_index, load_sentence_model  # noqa: E402
from src.retrieval.ranking import top_k_indices  # noqa: E402
from src.retrieval.retriever import Retriever  # noqa: E402

RESULTS = SETTINGS.paths.results_dir
GOEMOTIONS_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity", "desire",
    "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief", "joy",
    "love", "nervousness", "optimism", "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]
GOEMOTIONS_DATASET = ("google-research-datasets/go_emotions", "simplified/test-00000-of-00001.parquet",
                      "add492243ff905527e67aeb8b80c082af02207c3")
HARTMANN = ("j-hartmann/emotion-english-distilroberta-base", "0e1cd914e3d46199ed785853e12b57304e04178b")
HARTMANN_TO_APP = {"anger": "anger", "disgust": "anger", "fear": "fear", "joy": "joy", "neutral": "neutral",
                   "sadness": "sadness", "surprise": "neutral"}


def _write(name: str, content: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(content, encoding="utf-8")
    print(f"  wrote results/{name}")


def _md_table(header: list[str], rows: list[list]) -> str:
    def fmt(x):
        return f"{x:.3f}" if isinstance(x, float) else str(x)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


# ============================================================== retrieval
def evaluate_retrieval() -> dict:
    print("Retrieval evaluation")
    verses = load_corpus()
    model = load_sentence_model()
    retriever = Retriever(verses, load_index(verses), model)
    legacy = np.load(SETTINGS.paths.legacy_embeddings)
    if legacy.shape[0] != len(verses):
        raise SystemExit("Legacy embeddings do not align with the corpus")
    qrels = json.loads((SETTINGS.paths.eval_dir / "retrieval_qrels.json").read_text(encoding="utf-8"))["queries"]
    clf = EmotionClassifier()
    clf.load()
    predicted = {q["qid"]: clf.predict(q["query"]).label for q in qrels}

    def legacy_rank(q):
        sims = legacy @ retriever.embed(q["query"])
        return [verses[i].verse_id for i in top_k_indices(sims, 10)]

    def run(method, emotion_key, translated_only=False):
        def f(q):
            emo = None if emotion_key is None else (q["emotion"] if emotion_key == "gold" else predicted[q["qid"]])
            return [r.verse.verse_id for r in retriever.search(q["query"], emo, method, 10, translated_only)]
        return f

    experiments = [
        ("Legacy: original app (Sanskrit full_text embeddings)", legacy_rank),
        ("Baseline: semantic search on English corpus", run("semantic", None)),
        ("A: emotion-enriched query (predicted emotion)", run("emotion_query", "pred")),
        ("B: emotion-aware re-ranking (predicted emotion)", run("emotion_rerank", "pred")),
        ("C: hybrid BM25 + semantic", run("hybrid", None)),
        ("Keyword-only BM25 (fallback path)", run("lexical", None)),
        ("A*: emotion-enriched query (gold emotion)", run("emotion_query", "gold")),
        ("B*: emotion-aware re-ranking (gold emotion)", run("emotion_rerank", "gold")),
        ("Baseline, translated verses only", run("semantic", None, True)),
        ("B, translated verses only (app default)", run("emotion_rerank", "pred", True)),
        ("C, translated verses only", run("hybrid", None, True)),
    ]
    rows, per_query = [], []
    for name, fn in experiments:
        ms = []
        for q in qrels:
            ranked = fn(q)
            rel = q["relevant"]
            m = {"P@5": precision_at_k(ranked, rel, 5), "R@10": recall_at_k(ranked, rel, 10),
                 "MRR@10": reciprocal_rank(ranked, rel, 10), "nDCG@10": ndcg_at_k(ranked, rel, 10)}
            ms.append(m)
            per_query.append({"experiment": name, "qid": q["qid"], **{k: round(v, 4) for k, v in m.items()},
                              "top5": " ".join(ranked[:5])})
        mean = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        rows.append([name, mean["P@5"], mean["R@10"], mean["MRR@10"], mean["nDCG@10"]])
        print(f"  {name:55s} " + "  ".join(f"{k}={v:.3f}" for k, v in mean.items()))

    # Sensitivity of re-ranking to beta (reported for transparency; default beta was fixed beforehand).
    sens = []
    import dataclasses
    from src import config as cfg_mod
    original = cfg_mod.SETTINGS.retrieval
    for beta in (0.0, 0.1, 0.2, 0.3, 0.5):
        object.__setattr__(cfg_mod.SETTINGS, "retrieval", dataclasses.replace(original, alpha=1 - beta, beta=beta))
        f = run("emotion_rerank", "pred")
        nd = float(np.mean([ndcg_at_k(f(q), q["relevant"], 10) for q in qrels]))
        sens.append([beta, nd])
    object.__setattr__(cfg_mod.SETTINGS, "retrieval", original)

    emo_acc = float(np.mean([predicted[q["qid"]] == q["emotion"] for q in qrels]))
    md = [
        "# Retrieval evaluation", "",
        f"Queries: {len(qrels)} (data/eval/retrieval_qrels.json, author-curated, graded 0/1/2). "
        f"Corpus: {len(verses)} verses. Embedding model: {SETTINGS.models.embedding_model}.", "",
        _md_table(["Experiment", "P@5", "R@10", "MRR@10", "nDCG@10"], rows), "",
        f"Emotion classifier agreed with the query's annotated emotion on {emo_acc:.0%} of queries "
        "(stress/loneliness queries can never match because the model has no such labels).", "",
        "## Re-ranking sensitivity to beta (alpha = 1 - beta, predicted emotion)", "",
        "Default beta = 0.2 was set before evaluation; this sweep is on the same queries and is not a tuning result.",
        "", _md_table(["beta", "nDCG@10"], sens), "",
    ]
    _write("retrieval_metrics.md", "\n".join(md))
    with (RESULTS / "retrieval_per_query.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_query[0]))
        w.writeheader()
        w.writerows(per_query)
    print("  wrote results/retrieval_per_query.csv")
    return {"rows": rows, "sensitivity": sens}


# ================================================================ emotion
def _hartmann_predict(texts: list[str]) -> list[dict[str, float]]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(HARTMANN[0], revision=HARTMANN[1])
    model = AutoModelForSequenceClassification.from_pretrained(HARTMANN[0], revision=HARTMANN[1]).eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    out = []
    for i in range(0, len(texts), 64):
        enc = tok(texts[i:i + 64], truncation=True, max_length=128, padding=True, return_tensors="pt")
        with torch.inference_mode():
            probs = torch.softmax(model(**enc).logits, -1).numpy()
        for row in probs:
            app: dict[str, float] = {}
            for lab, p in zip(labels, row):
                a = HARTMANN_TO_APP[lab]
                app[a] = max(app.get(a, 0.0), float(p))
            out.append(app)
    return out


def _argmax(scores: dict[str, float]) -> str:
    return max(scores.items(), key=lambda kv: (kv[1], -APP_EMOTIONS.index(kv[0])))[0]


def _predict_all(texts: list[str]) -> dict[str, list[dict[str, float]]]:
    clf = EmotionClassifier()
    if not clf.load():
        raise SystemExit(f"Emotion model unavailable: {clf.load_error}")
    t0 = time.time()
    raw = []
    for i in range(0, len(texts), 64):
        raw.extend(clf.raw_scores(texts[i:i + 64]))
    goemo = [map_goemotions(r) for r in raw]
    print(f"  GoEmotions RoBERTa: {len(texts)} texts in {time.time() - t0:.1f}s")
    t0 = time.time()
    hart = _hartmann_predict(texts)
    print(f"  Hartmann DistilRoBERTa: {len(texts)} texts in {time.time() - t0:.1f}s")
    return {
        "roberta-base-go_emotions (selected)": goemo,
        "emotion-english-distilroberta-base (comparison)": hart,
        "keyword fallback (rule-based)": [keyword_scores(t) for t in texts],
    }


def evaluate_checkins() -> dict:
    print("Emotion check-in evaluation")
    rows = list(csv.DictReader((SETTINGS.paths.eval_dir / "emotion_checkins.csv").open(encoding="utf-8")))
    texts = [r["text"] for r in rows]
    preds = _predict_all(texts)
    md = ["# Emotion classification: app-style check-ins", "",
          f"{len(rows)} short check-ins written for this project (data/eval/emotion_checkins.csv), one label each. "
          "This is a small, author-written sanity set, not a benchmark. Items tagged `manual_only` "
          "(stress, loneliness) are excluded from model metrics because no model here has those labels; "
          "they are listed separately.", ""]
    summary = []
    errors = []
    eval_rows = [r for r in rows if r["tags"] != "manual_only"]
    eval_idx = [i for i, r in enumerate(rows) if r["tags"] != "manual_only"]
    labels = list(MODEL_SUPPORTED)
    for name, scores in preds.items():
        y_true = [r["label"] for r in eval_rows]
        y_pred = [_argmax(scores[i]) for i in eval_idx]
        rep = classification_report(y_true, y_pred, labels)
        top2 = np.mean([r["label"] in [k for k, _ in sorted(scores[i].items(), key=lambda kv: -kv[1])[:2]]
                        for r, i in zip(eval_rows, eval_idx)])
        by_tag = {}
        for tag in sorted({r["tags"] for r in eval_rows}):
            idx = [j for j, r in enumerate(eval_rows) if r["tags"] == tag]
            by_tag[tag] = float(np.mean([y_true[j] == y_pred[j] for j in idx]))
        summary.append([name, rep["accuracy"], rep["macro"]["f1"], float(top2)] + [by_tag[t] for t in sorted(by_tag)])
        for r, i in zip(rows, range(len(rows))):
            errors.append({"model": name, "id": r["id"], "tags": r["tags"], "text": r["text"], "gold": r["label"],
                           "pred": _argmax(scores[i]),
                           "top3": "; ".join(f"{k}:{v:.2f}" for k, v in sorted(scores[i].items(), key=lambda kv: -kv[1])[:3])})
        if name.endswith("(selected)"):
            cm = confusion_matrix(y_true, y_pred, labels)
            md += ["## Confusion matrix (selected model; rows = gold, columns = predicted)", "",
                   _md_table(["gold \\ pred"] + labels, [[labels[i]] + cm[i] for i in range(len(labels))]), ""]
    tags = sorted({r["tags"] for r in eval_rows})
    md = md[:5] + ["## Summary", "", _md_table(["Classifier", "Accuracy", "Macro-F1", "Top-2 hit"] +
                                                 [f"acc[{t}]" for t in tags], summary), ""] + md[5:]
    sel = "roberta-base-go_emotions (selected)"
    md += ["## Manual-only categories (model output shown for reference)", "",
           _md_table(["id", "text", "gold", "selected-model prediction (top-3)"],
                     [[e["id"], e["text"], e["gold"], e["top3"]] for e in errors
                      if e["model"] == sel and e["tags"] == "manual_only"]), "",
           "## Errors of the selected model", "",
           _md_table(["id", "tags", "text", "gold", "pred", "top-3"],
                     [[e["id"], e["tags"], e["text"], e["gold"], e["pred"], e["top3"]] for e in errors
                      if e["model"] == sel and e["tags"] != "manual_only" and e["gold"] != e["pred"]]), ""]
    _write("emotion_checkins.md", "\n".join(md))
    with (RESULTS / "emotion_checkins_predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(errors[0]))
        w.writeheader()
        w.writerows(errors)
    for s in summary:
        print(f"  {s[0]:48s} acc={s[1]:.3f} macroF1={s[2]:.3f} top2={s[3]:.3f}")
    return {"summary": summary}


def evaluate_goemotions(limit: int | None = None) -> dict:
    print("GoEmotions test-split evaluation")
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(GOEMOTIONS_DATASET[0], GOEMOTIONS_DATASET[1], repo_type="dataset",
                           revision=GOEMOTIONS_DATASET[2])
    df = pd.read_parquet(path)
    keep_text, keep_label = [], []
    for text, labs in zip(df["text"], df["labels"]):
        apps = {GOEMOTIONS_TO_APP.get(GOEMOTIONS_LABELS[int(i)]) for i in labs} - {None}
        if len(apps) == 1:
            keep_text.append(text)
            keep_label.append(apps.pop())
    if limit:
        keep_text, keep_label = keep_text[:limit], keep_label[:limit]
    print(f"  {len(df)} test examples; {len(keep_text)} map to exactly one app category")
    preds = _predict_all(keep_text)
    labels = list(MODEL_SUPPORTED)
    summary, md_cms = [], []
    for name, scores in preds.items():
        y_pred = [_argmax(s) for s in scores]
        rep = classification_report(keep_label, y_pred, labels)
        summary.append([name, rep["accuracy"], rep["macro"]["precision"], rep["macro"]["recall"], rep["macro"]["f1"]])
        per = [[lab, rep["per_class"][lab]["precision"], rep["per_class"][lab]["recall"],
                rep["per_class"][lab]["f1"], rep["per_class"][lab]["support"]] for lab in labels]
        cm = confusion_matrix(keep_label, y_pred, labels)
        md_cms += [f"### {name}", "", _md_table(["class", "precision", "recall", "F1", "support"], per), "",
                   "Confusion matrix (rows = gold, columns = predicted):", "",
                   _md_table(["gold \\ pred"] + labels, [[labels[i]] + cm[i] for i in range(len(labels))]), ""]
        print(f"  {name:48s} acc={rep['accuracy']:.3f} macroF1={rep['macro']['f1']:.3f}")
    md = ["# Emotion classification: GoEmotions test split (mapped to app categories)", "",
          f"Source: `{GOEMOTIONS_DATASET[0]}` `{GOEMOTIONS_DATASET[1]}` ({len(df)} Reddit comments). "
          f"Gold GoEmotions labels are mapped with `src/emotion/taxonomy.py`; the {len(keep_text)} examples whose "
          "labels map to exactly one app category are kept. Prediction = argmax over app categories.", "",
          "Caveats: the selected model was fine-tuned on the GoEmotions *train* split, so this is an in-domain "
          "held-out test. The comparison model's training data reportedly includes GoEmotions as one of six "
          "sources, and it has no labels for anxiety, confusion or gratitude, so it cannot score on those classes. "
          "Reddit comments differ from first-person emotional check-ins.", "",
          "## Summary", "", _md_table(["Classifier", "Accuracy", "Macro-P", "Macro-R", "Macro-F1"], summary), "",
          "## Per-class results", ""] + md_cms
    _write("emotion_goemotions.md", "\n".join(md))
    return {"summary": summary}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["retrieval", "checkins", "goemotions", "all"])
    ap.add_argument("--limit", type=int, default=None, help="limit GoEmotions examples (debug)")
    args = ap.parse_args()
    out = {}
    if args.what in ("retrieval", "all"):
        out["retrieval"] = evaluate_retrieval()
    if args.what in ("checkins", "all"):
        out["checkins"] = evaluate_checkins()
    if args.what in ("goemotions", "all"):
        out["goemotions"] = evaluate_goemotions(args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
