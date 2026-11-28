"""Pre-download the pinned models into the Hugging Face cache (used by the Dockerfile)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import snapshot_download  # noqa: E402

from src.config import SETTINGS  # noqa: E402


def main() -> None:
    m = SETTINGS.models
    for repo, rev in ((m.embedding_model, m.embedding_revision), (m.emotion_model, m.emotion_revision)):
        path = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.txt", "*.safetensors", "merges.txt",
                                                                     "vocab.*", "1_Pooling/*"])
        print(f"{repo}@{rev[:10]} -> {path}")


if __name__ == "__main__":
    main()
