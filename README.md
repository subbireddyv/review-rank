# Fuzzy recommendations from product reviews

Reads a product review, works out how positive and how helpful it is, and turns that into a score from
0 to 10 with fuzzy rules you can read. A recommender then ranks products for each user.

**Live demo:** https://subbireddyv.github.io/fuzzy_bert_lstm/ The model runs in your browser.

**Read more:** [report (Word)](docs/Fuzzy-Reviews-Report.docx) · [slides (PowerPoint)](docs/Fuzzy-Reviews-Slides.pptx) · [model card](MODEL_CARD.md)

## Results

Every number comes from a file in [`results/`](results). Sentiment on the same 14,971 test reviews:

| Model | Accuracy | Macro F1 | AUC |
|---|---|---|---|
| Always "positive" | 80.7% | 0.298 | none |
| Frozen BERT + LSTM (first version, trained again) | 61.6% | 0.516 | 0.829 |
| TF-IDF + logistic regression | 85.2% | 0.650 | 0.906 |
| Small browser model, 24 MB | 86.6% | 0.664 | 0.912 |
| DistilBERT, sentiment only, 3 seeds | 87.1% ± 0.2 | 0.697 ± 0.003 | 0.928 ± 0.000 |
| **DistilBERT, sentiment and helpfulness, 3 seeds** | **87.7% ± 0.4** | **0.705 ± 0.008** | **0.933 ± 0.003** |

Four out of five reviews are positive, so accuracy alone says little. Macro F1 counts the three labels
equally. Except for the first two rows, decision offsets chosen on validation reviews are used. Without
them DistilBERT reaches 89.1% ± 0.2 accuracy, but a macro F1 of only 0.682 ± 0.023.

What helped and what did not:

| Idea | Compared with | Result | Kept |
|---|---|---|---|
| Reading 256 tokens | 128 tokens | macro F1 0.707 instead of 0.690 (validation) | yes |
| LSTM over every word | DistilBERT alone | 0.0001 macro F1, within chance (validation) | no |
| One model for two jobs | two models | about equal: macro F1 0.705 ± 0.008 and 0.697 ± 0.003, helpfulness error 0.157 ± 0.004 and 0.156 | yes, half the size |
| Predicted helpfulness | always the average | error 0.157 ± 0.004 instead of 0.204 | yes, as its own answer |
| Predicted helpfulness inside the fuzzy score | votes only | AUC 0.640 instead of 0.641 (validation) | no |
| Learned fuzzy rules | hand-written rules | AUC 0.667 instead of 0.649, may be chance | yes |
| Matrix factorisation | most popular | NDCG@10 0.0219 instead of 0.0145 | yes |
| Re-ranking with the fuzzy score | matrix factorisation | made validation worse, so its weight is 0 | no |
| Review search by meaning | keyword search | right review in the top 10 for 75.4% instead of 52.5% | yes |
| Highlighted words | random words | removing them changes 50.4% of answers instead of 10.8% | yes |

The fuzzy score explains a product. It does not predict better than the plain average of the stars:
AUC 0.641 against 0.648 on validation products.

## How it works

```mermaid
flowchart LR
  R["Review text"] --> D["DistilBERT<br/>one model, two answers"]
  D --> S["Sentiment<br/>calibrated probabilities"]
  D --> H["Helpfulness<br/>for reviews without votes"]
  S --> F["Fuzzy rules<br/>score 0 to 10"]
  V["Reader votes"] --> F
  U["What users liked"] --> M["Matrix factorisation<br/>personal ranking"]
```

- **Sentiment.** 1-2 stars are negative, 3 neutral, 4-5 positive.
- **Fuzzy rules.** Each review is partly negative, mixed or positive, and partly unhelpful, disputed or
  helpful. Every matching rule counts by its share. Without votes, sentiment decides alone.
- **Ranking.** Each user's latest reviews are held out. Their text and stars are never used to recommend.

## Run it

Python 3.15 and Node 26. On Windows, in PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\venv\Scripts\python.exe -m pytest
```

The second line is for an NVIDIA GPU. Without one, leave it out. The tests need no GPU and no dataset.

`.\venv\Scripts\python.exe main.py` downloads the reviews (496 MB) and trains and measures the first version.
The other results, in order:

| Command | Makes |
|---|---|
| `baselines.py`, `helpfulness.py`, `rank_products.py` | Simple baselines |
| `finetune.py --name shared_256 --max-len 256 --tasks sentiment helpfulness --test` | The best model, about 25 minutes on an RTX 3050 with 4 GB |
| `finetune.py --name small_shared --encoder nreimers/MiniLM-L6-H384-uncased --tasks sentiment helpfulness --epochs 3 --learning-rate 5e-5 --test` | The browser model |
| `summarise.py` | Averages over seeds and the check of the LSTM. It needs the runs `shared_256` and `distilbert_256` with their `_seed43` and `_seed44` versions, and `distilbert_256_lstm` |
| `compare_fuzzy.py --sentiment shared_256 --helpfulness shared_256` | Fuzzy rules |
| `personal.py --sentiment shared_256` | Personal ranking |
| `review_search.py`, `explain.py --sentiment shared_256` | Search and explanations |
| `package_model.py --model small_shared` | The files for the demo |

A stopped training run continues from its last checkpoint when the same command is started again.

The demo, after packaging:

```powershell
cd demo
npm.cmd ci --ignore-scripts
node build.mjs
node check_page.mjs
```

This builds `demo/site` and tests it in Chrome at phone and laptop size.

## Releases

- `ci.yml` runs lint, tests, a tiny training run and a demo build on every push.
- `model-check.yml` measures the packaged model on 2,000 fixed test reviews and blocks it if it is worse than
  TF-IDF or the released model. The limits are in [`model_check.json`](model_check.json). A deliberately
  damaged model with a macro F1 of 0.437 was blocked.
- `release.yml` runs for a tag such as `v1.0.0`: model check, release, demo, then one prediction on the live page.
  To roll back, run it by hand with an older tag.
- `weekly.yml` checks the live demo and known vulnerable packages.

## Known limits

- Neutral reviews are hard: many three-star reviews read like praise or like a complaint.
- Only English reviews of electronics up to 2014. The 100,000 sentiment reviews are the first rows of the
  file and cover few products.
- The latest reviews are held out per user, not from one date on, so other users' later reviews are in the
  training data. This may help the rankings that learn from other users most.
- Ranking scores are low in absolute terms, because each user has only one or two held-out products among
  44,697.
- On Windows with an NVIDIA card, `main.py` ends with an error code after its results are saved. This comes from
  PyTorch, when an LSTM with dropout has run on the card.
- The 61 search questions were written for this test, not by shoppers.

Data: [Amazon Electronics 5-core](https://snap.stanford.edu/data/amazon/productGraph/), J. McAuley, UC San Diego.
