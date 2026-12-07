from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from src.data.loader import Verse  # noqa: E402
from src.retrieval.lexical import tokenize  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: uses real downloaded models (slow)")


class FakeSentenceModel:
    """Deterministic bag-of-words hashing embedder standing in for SentenceTransformer."""

    dim = 64

    def encode(self, texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            out[i] = out[i] / n if n else out[i]
        return out


def make_verse(vid: str, translation: str, gloss: str = "", purport: str = "") -> Verse:
    ch, vs = (int(x) for x in vid.split("."))
    return Verse(verse_id=vid, chapter=ch, verse=vs, sanskrit="धर्म", transliteration="dharma",
                 word_meanings=gloss or "dharma—duty", translation=translation, purport=purport,
                 translation_ref=vid if translation else "", alignment_score=1.0 if translation else 0.0,
                 retrieval_text=translation or gloss.split("—")[-1], retrieval_text_source=(
                     "translation" if translation else "word_meanings"))


@pytest.fixture
def tiny_verses() -> list[Verse]:
    return [
        make_verse("2.47", "You have a right to perform your duty but not to the fruits of action. "
                           "Do not worry about results."),
        make_verse("2.62", "Contemplating sense objects creates attachment, from attachment desire, "
                           "and from desire anger arises."),
        make_verse("2.20", "For the soul there is neither birth nor death. Do not grieve for the body."),
        make_verse("6.35", "The restless mind is difficult to control but possible by practice and detachment."),
        make_verse("6.5", "", gloss="uddharet—elevate; ātmanā—by the mind; bandhuḥ—friend; alone—alone"),
        make_verse("9.26", "If one offers with love and devotion a leaf, a flower, a fruit or water, I accept it "
                           "with gratitude."),
    ]


@pytest.fixture
def fake_model() -> FakeSentenceModel:
    return FakeSentenceModel()


@pytest.fixture
def tiny_retriever(tiny_verses, fake_model):
    from src.retrieval.embeddings import encode
    from src.retrieval.retriever import Retriever

    emb = encode(fake_model, [v.retrieval_text for v in tiny_verses])
    return Retriever(tiny_verses, emb, fake_model)
