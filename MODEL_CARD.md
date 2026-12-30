# Model card: ReviewRank small browser model

The model behind the ReviewRank demo. It reads an English product review and answers two questions: is it
negative, neutral or positive, and how helpful would other readers find it?

| | |
|---|---|
| Base model | `nreimers/MiniLM-L6-H384-uncased`, fine-tuned for both tasks at once |
| Size | 24 MB, weights stored in 8 bits (ONNX) |
| Reads | The first 128 tokens, about 95 words |
| Training data | 69,634 Amazon Electronics reviews for sentiment, 41,914 other reviews with at least 5 votes for helpfulness |
| Labels | Stars: 1-2 negative, 3 neutral, 4-5 positive. Helpfulness: share of voters who found the review helpful |

## Results

Sentiment on 14,971 test reviews (`results/small_shared_test.json`):

| Model | Accuracy | Macro F1 | AUC |
|---|---|---|---|
| This model | 86.6% | 0.664 | 0.912 |
| TF-IDF + logistic regression | 85.2% | 0.650 | 0.906 |
| Large model (DistilBERT, 3 seeds) | 87.7% ± 0.4 | 0.705 ± 0.008 | 0.933 ± 0.003 |

F1 for each label: negative 0.710, neutral 0.341, positive 0.940. Neutral is the weak spot.

Trained on Electronics only, it reaches a macro F1 of 0.671 on Home and Kitchen reviews and 0.656 on Toys
and Games (`results/other_data_home.json`, `results/other_data_toys.json`).

Helpfulness on 9,000 test reviews: the average error is 0.161. Always guessing the average
gives 0.204, TF-IDF 0.170.

These numbers were measured before the weights were stored in 8 bits. The model check measures the
packaged file on 2,000 of the test reviews: accuracy 86.9%, macro F1 0.661, AUC 0.914
(`results/model_check.json`).

Probabilities are calibrated with one temperature, and the answer uses offsets that favour the two rarer
labels. Both were chosen on validation reviews.

## Use it for

Showing how the project works, on English reviews of products like those it was tested on.

## Do not use it for

- Decisions about people or about removing reviews. It cannot tell whether a review is honest.
- Other languages, other kinds of text, or products that did not exist in 2014.

## Known mistakes

- Reviews whose stars do not match the words.
- Complaints about, or praise for, another product.
- Three-star reviews, which often read like praise or like a complaint.
- Rhetorical questions and sarcasm.

The demo shows made-up examples of these, each of which the model really gets wrong.

## Data

Amazon Electronics 5-core reviews, 1999 to 2014, collected by J. McAuley (UC San Diego). The reviews
were written by people who chose to write one, and four out of five are positive. The demo and the
model package contain no reviews from this data.
