# ReviewRank: Product Recommendations from Customer Reviews

## In short

ReviewRank reads a product review, works out how positive and how helpful it is, and turns that into a score from
0 to 10 with rules a person can read; it also recommends products to each user. The best model labels 87.7% of
14,971 unseen reviews correctly, compared with 85.2% for a simple word-counting model and 80.7% for always answering
"positive". The most interesting finding is that the LSTM, the extra layer the project was once named after, takes 28%
more training time and brings no clear gain over a single simple layer, so it was removed. I built the language models,
the recommender, a demo that runs in the browser, and the CI that tests every push and blocks a worse model before a
release.

![A made-up review is typed into the demo page. A paper receipt prints next to it with the sentiment, the fuzzy rules used, a score of 1.1 out of 10 and the predicted helpfulness. Below it, the words that decided the answer are marked in yellow and lilac.](docs/demo.gif)

*The demo page prints a receipt for a made-up review, recorded on a laptop at real speed.*

**Live demo:** [subbireddyv.github.io/review-rank](https://subbireddyv.github.io/review-rank/)

**Read more:** [report (Word)](docs/ReviewRank-Report.docx) · [slides (PowerPoint)](docs/ReviewRank-Slides.pptx) · [model card](MODEL_CARD.md) · [all results with 95% ranges](docs/results.md)

The project began as "Fuzzy BERT LSTM", a frozen BERT with an LSTM on top. The LSTM was removed: on the
fine-tuned model it does not clearly beat a single linear layer, and it costs more time.

- **Frozen** means that the language model stays as it was downloaded, and only the new layer on top learns.
- **Fine-tuned** means that the language model itself also learns from the reviews.

## Results

Every number comes from a file in [`results/`](results). Four words used in the table:

- **Macro F1** is the average of one score per label, from 0 to 1, which is high only if the model finds most reviews
  of that label and is usually right when it names it.
- **AUC** is the chance that a review with a label gets a higher score for it than a review without it, averaged over
  the labels, where 0.5 is guessing.
- A **seed** is the number that fixes the random choices of a training run, so three seeds mean three separate runs.
- **Offsets** are small fixed bonuses for the rarer labels, added before the model picks its answer.

Sentiment on the same 14,971 test reviews:

| Model | Accuracy | Macro F1 | AUC |
|---|---|---|---|
| Always "positive" | 80.7% | 0.298 | none |
| Frozen BERT + LSTM (first version, trained again) | 61.6% | 0.516 | 0.829 |
| TF-IDF + logistic regression | 85.2% | 0.650 | 0.906 |
| Small browser model, 24 MB | 86.6% | 0.664 | 0.912 |
| DistilBERT, sentiment only, 3 seeds | 87.1% ± 0.2 | 0.697 ± 0.003 | 0.928 ± 0.000 |
| **DistilBERT, sentiment and helpfulness, 3 seeds** | **87.7% ± 0.4** | **0.705 ± 0.008** | **0.933 ± 0.003** |

Four out of five reviews are positive, so accuracy alone says little. Macro F1 counts the three labels
equally. All rows except the first two use offsets, which were chosen on validation reviews.

The same models on other products, without more training: macro F1 0.715 on Home and Kitchen and 0.699 on
Toys and Games. Neither differs clearly from the 0.705 on Electronics.

### Three questions, with predictions written down before the runs

| Question | Prediction | Result |
|---|---|---|
| Does an LSTM help when the encoder is frozen, but not when it is fine-tuned? | Yes | **Wrong.** Frozen, it did not clearly beat a dense network of the same size. Fine-tuned, it beat the dense network by 0.011 (Electronics) and 0.013 (Home and Kitchen), but did not clearly beat a single linear layer |
| Does it help more when there is little training data? | Only with a frozen encoder | **Wrong.** Its gain over the dense network was clearly larger with little data only for the fine-tuned encoder on Home and Kitchen |
| Do fuzzy rules beat logistic regression on the same two inputs? | No clear difference | **Right.** AUC 0.667 against 0.664 on Electronics, 0.648 against 0.644 on Home and Kitchen |

"Clear" means still clear after a correction for making 67 comparisons.

![Macro F1 of three heads against the number of training reviews](docs/charts/heads.png)

An LSTM takes 28% more training time and 27% more prediction time than a linear layer,
encoder included.

### What helped and what did not

**NDCG@10** scores a list of ten recommended products from 0 to 1, and is higher when products the user really went on
to like are in the list and near its top.

| Idea | Compared with | Result | Kept |
|---|---|---|---|
| Fine-tuning DistilBERT | TF-IDF | macro F1 0.705 ± 0.008 instead of 0.650 | yes |
| Reading 256 tokens | 128 tokens | macro F1 0.707 instead of 0.690 (validation) | yes |
| LSTM on the fine-tuned model | one linear layer | no clear gain | no |
| One model for two jobs | two models | no clear difference in either job | yes, half the size |
| Stars as an input for helpfulness | text only | error 0.153 ± 0.001 instead of 0.156 ± 0.001: clear, but small | no, it needs a second model |
| Predicted helpfulness inside the fuzzy score | votes only | AUC 0.640 instead of 0.641 (validation) | no |
| Learned fuzzy rules | hand-written rules | clearly better on Home and Kitchen, not clear on Electronics | yes |
| Similar users | matrix factorisation | NDCG@10 0.0304 instead of 0.0241 | yes |
| Review text in the ranking | similar users alone | no clear gain | no |
| Fuzzy score in the ranking | similar users alone | best weight is 0 | no |
| Review search by meaning | keyword search | right review in the top 10 for 75.4% instead of 52.5% | yes, but not in the demo |
| Highlighted words, large model | random words | removing them changes 50.4% of answers instead of 10.8% | yes |

The fuzzy score explains a product. It does not predict better than the plain average of the stars.

The 61 search questions were written after reading the reviews, not by shoppers. The lead of the search by
meaning has a wide 95% range, 11 to 34 percentage points. On a computer without an NVIDIA card one question
fewer is found, because of rounding. The demo has no search, because it would publish real Amazon reviews and
their dataset states no license.

### Problems and fixes

| Problem | Fix | Result |
|---|---|---|
| The first version, a frozen BERT with an LSTM, did worse than TF-IDF. Trained again, it reached 61.6% accuracy and a macro F1 of 0.516, against 85.2% and 0.650 | Fine-tune DistilBERT | 87.7% accuracy and a macro F1 of 0.705, average of three runs |
| The LSTM of the first version got one summary vector per review, so it had no sequence of words to read | Give it the vector of every word, and compare it with a linear layer and with a dense network of about the same size | On the fine-tuned model, no clear gain over the linear layer. It was removed |
| Some training reviews were copies of validation or test reviews, or of each other | Remove these copies from the training reviews | 69,634 training reviews are left |
| About 81% of the reviews are positive, so models answered "neutral" too rarely: TF-IDF only 159 times for 1,195 neutral test reviews | Judge by macro F1, and add offsets chosen on validation reviews | Macro F1 rises from 0.566 to 0.650 for TF-IDF and from 0.682 to 0.705 for DistilBERT. Accuracy falls by less than 1.5 points for both |
| The first ranking test always gave 0. It left out the products a user had already reviewed, but only those counted as right | Hold out later reviews of each user, and count the products they liked there | The methods can be compared: NDCG@10 from 0.0046 to 0.0312 |
| That test lets a method learn from later reviews of other users | A second test with one cut-off date for everybody | The lead of similar users over the most popular products falls from 0.0159 to 0.0033 and is no longer clear |
| Predicting 128 long reviews at once did not fit into 4 GB of graphics memory | Limit each prediction batch by its number of tokens, not of reviews | Reviews of up to 256 tokens fit on the same card |
| Python crashed on exit after an LSTM with built-in dropout had run on an NVIDIA card under Windows | Build the LSTM one layer at a time, with separate dropout between the layers | Python ends normally |

### Recommendations, tested in two ways

| Method, NDCG@10 | Latest reviews of each user held out | Everything after one date held out |
|---|---|---|
| Average stars | 0.0076 | 0.0111 |
| Most popular | 0.0145 | 0.0157 |
| Similar products | 0.0284 | 0.0130 |
| Matrix factorisation | 0.0241 | 0.0174 |
| **Similar users** | **0.0304** | **0.0190** |

The second test is closer to real use, because nothing from the future is known. There the lead of similar
users over the most popular products shrinks to 0.0033 and is no longer clear after the correction.

## How it works

```mermaid
flowchart LR
  R["Review text"] --> D["DistilBERT<br/>one model, two answers"]
  D --> S["Sentiment<br/>calibrated probabilities"]
  D --> H["Helpfulness<br/>shown, not used in the score"]
  S --> F["Fuzzy rules<br/>score 0 to 10"]
  V["Reader votes"] --> F
  U["What users liked"] --> M["Similar users<br/>personal ranking"]
```

- **Sentiment.** 1-2 stars are negative, 3 neutral, 4-5 positive.
- **Fuzzy rules.** Each review is partly negative, mixed or positive, and partly unhelpful, disputed or
  helpful. Every matching rule counts by its share. Without votes, sentiment decides alone.
- **Ranking.** Users who liked the same products as you decide what you see. The text and stars of a
  held-out review are never used.

## Related work

- [Sachdeva and McAuley (2020)](https://arxiv.org/abs/2005.12210) test recommenders that read reviews to
  predict star ratings, and find that recent complex models often lose to simple ones. This project predicts
  which products a user will like next, and also finds that review text adds nothing clear.
- [Nkhata et al. (2025)](https://arxiv.org/abs/2502.20682) put a bidirectional LSTM on BERT for movie reviews
  and report better scores than earlier models. The tables do not show their own BERT without the LSTM. Here
  every LSTM is compared with two other heads trained in the same way.
- [Nguyen et al. (2020)](https://arxiv.org/abs/2011.10426) add an LSTM and other layers to a fine-tuned BERT on
  Vietnamese reviews and see little change from the LSTM. The result here is similar. This project adds a frozen encoder,
  three training sizes, repeated runs and 95% ranges.
- [Karthik and Ganapathy (2021)](https://doi.org/10.1016/j.asoc.2021.107396) recommend products with fuzzy
  logic and sentiment analysis. The full text is behind a paywall and was not read, so it is not
  compared here.

Comparing simple and complex models is not new, and neither are the methods used here.

## Run it

The steps are for Windows and PowerShell. On a new computer, install these programs first, then open a new PowerShell
window:

- [Python 3.15](https://www.python.org/downloads/)
- [Node 26](https://nodejs.org/en/download), for the demo and for scoring your own reviews
- [Git](https://git-scm.com/downloads)
- An [NVIDIA driver](https://www.nvidia.com/en-us/drivers/), only to train on an NVIDIA GPU

Get the code:

```powershell
git clone https://github.com/subbireddyv/review-rank.git
cd review-rank
```

The datasets and the trained weights are not in the repository:

- **No download needed:** the tests and `rebuild.py` work without them.
- **Datasets:** `main.py` downloads the Electronics reviews, so run it first. `other_data.py`, `heads.py` and
  `compare_fuzzy.py --dataset home` download the other Amazon reviews they need. All files go to `data/`.
- **Trained weights:** `main.py` and `finetune.py` make them and save them in `models/`. The small model is also ready
  to download, see [Score your own reviews](#score-your-own-reviews).

Set up Python and run the tests:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\venv\Scripts\python.exe -m pytest
```

The second line is for an NVIDIA GPU. Without one, leave it out. The tests need no GPU and no dataset.

`.\venv\Scripts\python.exe rebuild.py` rebuilds every table and chart in `docs/` from the saved results in
about a minute, without a dataset or a GPU.

`.\venv\Scripts\python.exe main.py` downloads the reviews (496 MB) and trains and measures the first version.
The other results, in order:

| Command | Makes |
|---|---|
| `baselines.py`, `helpfulness.py`, `rank_products.py` | Simple baselines |
| `finetune.py --name shared_256 --max-len 256 --tasks sentiment helpfulness --test` | The best model, about 25 minutes on an RTX 3050 with 4 GB |
| `finetune.py --name small_shared --encoder nreimers/MiniLM-L6-H384-uncased --tasks sentiment helpfulness --epochs 3 --learning-rate 5e-5 --test` | The browser model |
| `summarise.py` | Averages over seeds, after the runs with `--seed 43` and `--seed 44` |
| `other_data.py --datasets home toys` | The finished models on other products |
| `compare_fuzzy.py --sentiment shared_256 --helpfulness shared_256` | Fuzzy rules, also with `--dataset home` |
| `personal.py --sentiment shared_256` | Personal ranking, also with `--split date` |
| `heads.py --datasets electronics home` | Three heads and three training sizes, about 8 hours |
| `head_costs.py` | Size and speed of each head |
| `review_search.py`, `explain.py --sentiment shared_256` | Search and explanations |
| `package_model.py --model small_shared` | The files for the demo |

A stopped training run continues from its last checkpoint when the same command is started again. Each
result file holds its settings, seed and package versions. To browse all runs, install
`requirements-tracking.txt` and run `track_experiments.py`.

The demo, after packaging:

```powershell
cd demo
npm.cmd ci --ignore-scripts
node build.mjs
node check_page.mjs
```

This builds `demo/site` and tests it in Chrome at phone and laptop size.

## Score your own reviews

`score_csv.mjs` reads a CSV file and writes a new one with the sentiment and the predicted helpfulness of each
review. It uses the small model on a normal processor, sends nothing over the internet and needs only Node 26. Set it
up once:

1. Install the packages: `npm.cmd ci --ignore-scripts --prefix demo`
2. Download `demo-model.zip` (21 MB) from the [releases page](https://github.com/subbireddyv/review-rank/releases)
   and unpack it into `dist/model`: `Expand-Archive demo-model.zip dist/model`.

Then name the file, the new file and the column that holds the text:

```powershell
node demo/score_csv.mjs reviews.csv scored.csv --text review_text
```

With three made-up reviews, `scored.csv` holds:

| id | review_text | predicted_sentiment | predicted_helpfulness |
|---|---|---|---|
| 1 | Works well, and the battery lasts all week. | positive | 0.837 |
| 2 | Stopped charging after three days. I sent it back. | negative | 0.472 |
| 3 | It is okay. The sound is fine, but the strap feels cheap. | neutral | 0.551 |

Helpfulness is the predicted share of readers who would find the review helpful, from 0 to 1. The input file is never
changed, and the command stops if the new file already exists. The file must be separated by commas and saved as
UTF-8. The model reads the first 128 tokens of a review, about 95 words, and knows only English. The
[model card](MODEL_CARD.md) says how often it is wrong.

## Releases

- `ci.yml` runs lint, tests, a tiny training run and a demo build on every push, and checks that the published
  tables match the saved results.
- `model-check.yml` measures the packaged model on 2,000 fixed test reviews and blocks it if it is worse than
  TF-IDF or the released model. The limits are in [`model_check.json`](model_check.json). A deliberately
  damaged model with a macro F1 of 0.437 was blocked.
- `release.yml` runs for a tag such as `v1.0.0`: model check, release, demo, then the page test again
  on the live page.
  To roll back, run it by hand with an older tag.
- `weekly.yml` checks the live demo and known vulnerable packages.

## Known limits

- Neutral reviews are hard: many three-star reviews read like praise or like a complaint.
- Only English product reviews up to 2014. The 100,000 sentiment reviews are the first rows of the
  file and cover few products.
- Training was repeated with three seeds, not the five planned, because five would have taken more than 15 hours.
- Ranking scores are low in absolute terms, because each user has only a few held-out products among
  44,697. The best number of similar users is the largest one tried, so a larger one may do better.
- The rankings were tested on old data, not with real shoppers.

[`DATA.md`](DATA.md) lists the datasets and their terms. The code can also test on Yelp reviews, but those results are
not published here, because Yelp's terms ask for approval first.

## License

The code is under the [MIT License](LICENSE). The license does not cover the datasets: they belong to their
owners and have their own terms, listed in [`DATA.md`](DATA.md). The fonts of the demo,
[Schibsted Grotesk](demo/public/fonts/schibsted-grotesk-LICENSE.txt) and
[Martian Mono](demo/public/fonts/martian-mono-LICENSE.txt), are under the SIL Open Font License.
