# Deployment (free, no credit card)

## Choice of host

| Option | Free without a card? | Fit for this app |
|---|---|---|
| **Streamlit Community Cloud** | Yes. Sign in with GitHub. | **Chosen.** Native Streamlit host that deploys straight from this repo. Documented limits are about 2 CPU cores and up to ~2.7 GB RAM per app (Streamlit staff describe ~1 GB as guaranteed, with bursts above that). Apps sleep when idle. |
| Hugging Face Spaces (CPU Basic) | Unclear in 2026 | The docs list CPU Basic (2 vCPU, 16 GB) as free, but several 2026 forum reports say running compute Spaces now needs a PRO plan. Not relied on. |
| Docker on a VPS | No (needs billing) | `Dockerfile` provided for later use |

**Measured footprint** (local, CPU):
- The running `streamlit run app.py` server, with both models loaded and two check-ins processed, uses **948 MB** resident memory (current RSS = peak RSS).
- That fits under the ~2.7 GB cap but sits just below the 1 GB guaranteed figure.
- First start downloads about 600 MB of models from Hugging Face.

## One-time steps (need your GitHub login)

1. Make sure the branch you want to deploy is pushed to `github.com/Archi-shaw/GitaEmotionRecommender`, ideally merged into `main`.
2. Open <https://share.streamlit.io> and choose **Continue with GitHub**. Authorize Streamlit to read your repositories. No card is asked for.
3. Click **Create app** → **Deploy a public app from GitHub** (or "Yup, I have an app").
4. Fill in:
   - **Repository:** `Archi-shaw/GitaEmotionRecommender`
   - **Branch:** `main` (or the feature branch)
   - **Main file path:** `app.py`
   - **App URL:** pick a subdomain, e.g. `gita-emotion-recommender`
5. Open **Advanced settings** and set **Python version 3.12**. This matters: `requirements.txt` installs the small CPU-only PyTorch wheel only on Python 3.12 / Linux x86_64. Other versions fall back to the much larger CUDA build from PyPI.
6. *(Optional)* In **Secrets**, add any of:
   ```toml
   ANTHROPIC_API_KEY = "..."          # enables Claude reflection notes; leave out to use template notes
   # GITA_DISABLE_TRANSFORMER = "1"   # only if the app runs out of memory: uses the labelled keyword fallback
   ```
   Root-level secrets are exposed as environment variables, which is how `src/config.py` reads them. Never put keys in the repository.
7. Click **Deploy**. The first build installs dependencies (a few minutes). The first page load then downloads the models (about 1–2 minutes). Later loads are fast until the app sleeps.

## Verify the live app

1. Open the app URL and wait for "Loading the verse library…" to finish.
2. Click the example *"I am feeling anxious about my future…"* and then **Find guidance**. You should see:
   - **Anxiety**, with the "Detected by model" badge showing `SamLowe/roberta-base-go_emotions`.
   - Five verse cards, each with chapter and verse numbers, a translation and labelled reflection notes.
3. If the badge says **Keyword fallback**, the emotion model didn't load. Check **Manage app → Logs** for a download or memory error.
4. If the app restarts with "over its resource limits", add `GITA_DISABLE_TRANSFORMER = "1"` to Secrets and reboot. Retrieval stays semantic; emotion detection switches to the clearly labelled keyword fallback.

## Docker (any host)

```bash
docker build -t gita-emotion-recommender .
docker run --rm -p 8501:8501 gita-emotion-recommender
```

The image bakes in the models and runs offline. It was verified locally (3.77 GB image, healthy in about 6 s).

## Dependency installation notes

- Community Cloud installs `requirements.txt` with **uv**.
- An earlier version used `--extra-index-url` for CPU torch. uv rejects that mix ("numpy found on the PyTorch index but not at the requested version"), so the CPU wheel is now pinned by direct URL with an environment marker.
- Checks on the current `requirements.txt`, Python 3.12, Linux x86_64:
  - **uv** resolves all 74 packages, using the CPU torch wheel from the direct URL and no CUDA packages (`uv pip install --dry-run`).
  - **pip** resolves the same set (`pip install --dry-run`).
  - A full install plus the test suite (85 passed) had already succeeded in a fresh virtualenv with the earlier, index-based file, which uses the identical torch wheel.
  - The full uv install of the new file was stopped by the local machine running out of disk space, so it was not completed here.
