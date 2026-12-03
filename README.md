# Hybrid WSD for Low-Resource Indian Languages

**Hybrid Context-Aware Word Sense Disambiguation: A Statistical + Transformer Ensemble Approach with Real-Time Interactive Interface**

Picks the right meaning of an ambiguous Hindi word from its sentence:

| Sentence | Word | Predicted sense |
|---|---|---|
| काल ने उसका अंत कर दिया। | काल | **death** (not "time") |
| मुग़ल काल में ताजमहल बना। | काल | **time / era** |
| परीक्षा का फल कल आएगा। | फल | **result** (not "fruit") |
| नदी के तीर पर मंदिर है। | तीर | **shore** (not "arrow") |

## Architecture

```
sentence ──► find target word ──┬──► Layer 2  Statistical: TF-IDF char 2–4-gram Lesk ──► softmax(s / T_stat) ─┐
  (Layer 1 sense inventory)     │                                                                             ├─► w_stat·p_stat + w_tr·p_tr ──► sense
                                └──► Layer 3  Transformer: mBERT contextual embeddings ──► softmax(s / T_tr) ──┘        (Layer 4 hybrid)
                                                                                    Layer 5: ipywidgets / Streamlit / FastAPI
```

| Layer | Module | Notes |
|---|---|---|
| 1 Sense inventory | [hybrid_wsd/inventory.py](hybrid_wsd/inventory.py), [data/hi/](data/hi/) | 8 words × 2 senses × 5 examples, aligned with Hindi WordNet senses. Unicode-NFC normalised; inflected forms (फलों, सोने) map to the lemma. |
| 2 Statistical | [hybrid_wsd/statistical.py](hybrid_wsd/statistical.py) | Simplified Lesk, `TfidfVectorizer(analyzer="char_wb", ngram_range=(2,4))`. The target word is masked so only *context* is compared. Score = best cosine to any gloss/example. CPU-only, ~6 ms, no training. |
| 3 Transformer | [hybrid_wsd/transformer.py](hybrid_wsd/transformer.py) | `bert-base-multilingual-cased`. Sense = centroid of its example embeddings. `pooling="both"` averages sentence mean-pooling (last layer) and target-word pooling (mean of last 4 layers over the word's sub-tokens). Embeddings cached in `.cache/`. Swap in `google/muril-base-cased` or `ai4bharat/indic-bert` via `model_name`. |
| 4 Hybrid | [hybrid_wsd/hybrid.py](hybrid_wsd/hybrid.py) | `score = w_stat·norm(stat) + w_tr·norm(tr)`, default 0.4 / 0.6. See *Normalisation* below. |
| 5 Interface | [hybrid_wsd/gui.py](hybrid_wsd/gui.py), [apps/](apps/) | ipywidgets (dropdown, textarea, model toggle, weight slider, live bar chart); Streamlit app; FastAPI REST API. |
| Integrations | [hybrid_wsd/integrations.py](hybrid_wsd/integrations.py) | MT glossary hints, chatbot intent routing, search query expansion. |
| Evaluation | [hybrid_wsd/evaluate.py](hybrid_wsd/evaluate.py) | Accuracy, per-sense P/R/F1, latency, robustness (noisy / code-mixed), weight sweep → [results/](results/). |

### Normalisation

The two models' raw scores are on very different scales. TF-IDF cosines sit around 0–0.6, while mBERT cosines are squeezed into 0.8–0.95. Min-max normalisation is the obvious fix, but with two senses per word it turns each model into a hard 0/1 vote, so whichever weight is larger always wins. The weight sweep below shows this as a flat step.

Instead, each model's scores go through `softmax(score / T)`. The temperature `T` is the model's median top-1/top-2 margin, measured by **leave-one-out over the sense-inventory examples**, so no test data is used. Both models then express "a typical decision" with comparable confidence, and a model that is unusually sure about a sentence gets more say. Min-max is still available with `norm="minmax"`.

## Results (Hindi, `python -m hybrid_wsd.evaluate`)

| Set | Statistical | mBERT | **Hybrid (0.4/0.6)** |
|---|---|---|---|
| Test, n=64 (accuracy) | 84.4% | 95.3% | **96.9%** |
| Test (macro-F1) | 0.839 | 0.953 | **0.968** |
| Noisy / code-mixed, n=16 | 62.5% | 75.0% | **81.2%** |
| Latency (Intel Mac CPU, ms/sentence) | ~6 | ~90 | ~97 |

Leave-one-out accuracy on the inventory: statistical 0.69, mBERT 0.90.

![evaluation](results/evaluation.png)

Model settings (aggregation `max`, n-grams 2–4, pooling `both`) were chosen on **inventory leave-one-out accuracy**, not on the test set. Full per-sense F1, per-sentence predictions and the weight sweep are in [results/](results/).

**Caveats:** the test sets are small (64 + 16 sentences), so a single sentence moves accuracy by 1.6 points on test and 6 points on noisy. Treat these as a working demonstration, not a benchmark. Remaining errors are mostly code-mixed sentences where Romanised words such as "baat" or "jaldi" carry the meaning; neither model has seen them in the inventory.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt            # core + notebook
.venv/bin/pip install -r requirements-extras.txt     # optional: Streamlit, FastAPI
# one-time mBERT download (~714 MB)
.venv/bin/python -c "from transformers import AutoModel, AutoTokenizer as T; m='bert-base-multilingual-cased'; T.from_pretrained(m); AutoModel.from_pretrained(m)"
```

The pins in `requirements.txt` are a verified set for Python 3.9 on Intel macOS. On Colab, Linux or Apple Silicon, newer versions work too.

## Usage

```python
from hybrid_wsd import HybridWSD

wsd = HybridWSD.build("hi")                          # use_transformer=False for CPU/offline statistical-only mode
p = wsd.disambiguate("काल ने उसका अंत कर दिया।")       # word auto-detected; or pass word="काल"
p.sense, p.english, p.confidence                     # ('death', 'death / doom', 0.97)
p.normalised                                         # per-model probabilities
wsd.disambiguate(sentence, model="statistical")      # or "transformer" / "hybrid"
wsd.disambiguate(sentence, w_stat=0.7)               # per-call weight override
```

| What | Command |
|---|---|
| Notebook demo + GUI | `.venv/bin/jupyter notebook notebooks/hybrid_wsd_demo.ipynb` |
| Browser app | `.venv/bin/streamlit run apps/streamlit_app.py` |
| REST API | `.venv/bin/uvicorn apps.api:app --port 8000` then `POST /disambiguate {"sentence": "...", "model": "hybrid"}` (also `/translate-hints`, `/intent`, `/search-expand`, `/senses`, `/health`) |
| Evaluation | `.venv/bin/python -m hybrid_wsd.evaluate` (`--no-transformer`, `--model-name google/muril-base-cased`, `--pooling mean`) |
| Tests | `.venv/bin/python -m pytest tests` (`HYBRID_WSD_TEST_TRANSFORMER=1` to include the mBERT test) |

Set `HF_HUB_OFFLINE=1` after the first download to skip network checks.

## Extending

- **More words:** add entries to `data/hi/sense_inventory.json` with `forms`, and for each sense `english`, `gloss`, `synonyms` and 3–5 `examples`. No retraining is needed; mBERT embeddings for the new examples are computed and cached on first load.
- **More languages (Marathi, Bengali, Tamil):** create `data/<lang>/sense_inventory.json` (plus `test.json`/`noisy.json` for evaluation) with the same schema, then call `HybridWSD.build("<lang>")`. Tokenisation already covers the Indic Unicode blocks U+0900–U+0DFF.
- **Better embeddings:** `HybridWSD.build("hi", model_name="google/muril-base-cased")`.

## Scope

In scope: sentence-level WSD of inventory words in Hindi. Out of scope, as in the proposal: full WordNet coverage, multi-word expressions, document-level context and dialects. Code-mixed Hinglish is used only as a robustness *test*.
