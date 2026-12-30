# Results

Written by `rebuild.py` from the files in `results/`. Do not edit by hand.

## Sentiment on 14,971 Electronics test reviews

| Model | Runs | Accuracy | Macro F1 | AUC |
|---|---:|---:|---:|---:|
| Always positive | 1 | 0.807 | 0.298 | none |
| Frozen BERT + LSTM, first version | 1 | 0.616 | 0.516 | 0.829 |
| TF-IDF + logistic regression | 1 | 0.852 | 0.650 | 0.906 |
| Small browser model | 1 | 0.866 | 0.664 | 0.912 |
| DistilBERT, sentiment only | 3 | 0.871 ± 0.002 | 0.697 ± 0.003 | 0.928 ± 0.000 |
| DistilBERT, both tasks | 3 | 0.877 ± 0.004 | 0.705 ± 0.008 | 0.933 ± 0.003 |

## Models trained on Electronics, tested on other data without more training

| Data | Model | Macro F1 | 95% range | Fall from Electronics | 95% range |
|---|---|---:|---|---:|---|
| Electronics | TF-IDF | 0.650 | 0.639 to 0.661 |  |  |
| Electronics | DistilBERT, both tasks | 0.705 | 0.693 to 0.718 |  |  |
| Electronics | Small browser model | 0.664 | 0.653 to 0.675 |  |  |
| Home and Kitchen | TF-IDF | 0.652 | 0.640 to 0.664 | -0.002 | -0.018 to 0.014 |
| Home and Kitchen | DistilBERT, both tasks | 0.715 | 0.703 to 0.727 | -0.010 | -0.025 to 0.005 |
| Home and Kitchen | Small browser model | 0.671 | 0.659 to 0.683 | -0.008 | -0.024 to 0.009 |
| Toys and Games | TF-IDF | 0.630 | 0.618 to 0.643 | 0.020 | 0.004 to 0.037 |
| Toys and Games | DistilBERT, both tasks | 0.699 | 0.686 to 0.711 | 0.007 | -0.008 to 0.022 |
| Toys and Games | Small browser model | 0.656 | 0.643 to 0.669 | 0.008 | -0.009 to 0.025 |

## Macro F1 of three heads on DistilBERT, 3 runs each

| Data | Encoder | Training reviews | Average + linear layer | Dense network | LSTM |
|---|---|---:|---:|---:|---:|
| Electronics | frozen | 1,000 | 0.547 ± 0.009 | 0.552 ± 0.015 | 0.556 ± 0.010 |
| Electronics | frozen | 5,000 | 0.587 ± 0.003 | 0.617 ± 0.006 | 0.621 ± 0.005 |
| Electronics | frozen | 20,000 | 0.602 ± 0.002 | 0.660 ± 0.004 | 0.656 ± 0.002 |
| Electronics | fine-tuned | 1,000 | 0.577 ± 0.009 | 0.570 ± 0.022 | 0.592 ± 0.013 |
| Electronics | fine-tuned | 5,000 | 0.650 ± 0.005 | 0.644 ± 0.005 | 0.645 ± 0.006 |
| Electronics | fine-tuned | 20,000 | 0.673 ± 0.008 | 0.668 ± 0.010 | 0.679 ± 0.001 |
| Home and Kitchen | frozen | 1,000 | 0.556 ± 0.009 | 0.571 ± 0.007 | 0.571 ± 0.015 |
| Home and Kitchen | frozen | 5,000 | 0.594 ± 0.004 | 0.626 ± 0.009 | 0.635 ± 0.006 |
| Home and Kitchen | frozen | 20,000 | 0.606 ± 0.004 | 0.663 ± 0.003 | 0.670 ± 0.005 |
| Home and Kitchen | fine-tuned | 1,000 | 0.597 ± 0.010 | 0.571 ± 0.014 | 0.604 ± 0.007 |
| Home and Kitchen | fine-tuned | 5,000 | 0.659 ± 0.002 | 0.661 ± 0.002 | 0.666 ± 0.001 |
| Home and Kitchen | fine-tuned | 20,000 | 0.689 ± 0.005 | 0.689 ± 0.009 | 0.689 ± 0.001 |

## Cost of each head on a fine-tuned encoder (NVIDIA GeForce RTX 3050 Laptop GPU)

| Head | Parameters | Training, ms per review | Prediction, ms per review |
|---|---:|---:|---:|
| First word vector + linear layer | 2,307 | 4.863 | 1.264 |
| Average + linear layer | 2,307 | 5.071 | 1.346 |
| Dense network | 2,102,891 | 5.531 | 1.527 |
| LSTM | 2,102,787 | 6.474 | 1.714 |

## Does a product score predict whether later buyers like the product? (AUC)

| Score | Electronics validation | Electronics test | Home and Kitchen validation | Home and Kitchen test |
|---|---:|---:|---:|---:|
| Average stars | 0.648 | 0.663 | 0.672 | 0.645 |
| Average positive probability | 0.637 | 0.660 | 0.662 | 0.643 |
| First fuzzy rules | 0.631 | 0.660 | 0.648 | 0.633 |
| Hand-written rules | 0.627 | 0.649 | 0.648 | 0.626 |
| Learned rules | 0.641 | 0.667 | 0.664 | 0.648 |
| Logistic regression | 0.639 | 0.664 | 0.661 | 0.644 |
| Logistic regression with product term | 0.639 | 0.664 | 0.662 | 0.646 |

## Average error of predicted helpfulness on 9,000 test reviews, lower is better

| Model | Runs | Average error |
|---|---:|---:|
| Always the average | 1 | 0.204 |
| Average for the same stars | 1 | 0.176 |
| TF-IDF + ridge regression | 1 | 0.170 |
| TF-IDF + ridge regression, with stars | 1 | 0.160 |
| Small browser model | 1 | 0.161 |
| DistilBERT, both tasks | 3 | 0.157 ± 0.004 |
| DistilBERT, helpfulness only | 3 | 0.156 ± 0.001 |
| DistilBERT, helpfulness only, with stars | 3 | 0.153 ± 0.001 |

## Recommending products

| Method | NDCG@10, latest reviews of each user | Recall@10 | NDCG@10, one date for everybody | Recall@10 |
|---|---:|---:|---:|---:|
| Text match | 0.0046 | 0.0085 | 0.0028 | 0.0051 |
| Average sentiment | 0.0061 | 0.0096 | 0.0105 | 0.0128 |
| Fuzzy score | 0.0063 | 0.0103 | 0.0109 | 0.0139 |
| Average stars | 0.0076 | 0.0155 | 0.0111 | 0.0179 |
| Most popular | 0.0145 | 0.0256 | 0.0157 | 0.0228 |
| Similar products | 0.0284 | 0.0462 | 0.0130 | 0.0197 |
| Matrix factorisation | 0.0241 | 0.0400 | 0.0174 | 0.0280 |
| Similar users | 0.0304 | 0.0503 | 0.0190 | 0.0299 |
| Similar users + text | 0.0312 | 0.0520 | 0.0188 | 0.0295 |

## Search and explanations

| Measure | Result | Compared with |
|---|---:|---:|
| Right review in the top 10 (61 questions written after reading the reviews, not by shoppers) | 75.4% by meaning | 52.5% by keyword |
| Answers changed when one word in ten is removed | 50.4% for highlighted words | 10.8% for random words |

## Every main comparison, corrected for making many (Holm)

| Comparison | Difference | 95% range | Corrected p | Clear |
|---|---:|---|---:|---|
| electronics frozen 1000 lstm over dense | 0.0036 | -0.0036 to 0.0105 | 1.0000 | no |
| electronics frozen 5000 lstm over dense | 0.0043 | -0.0045 to 0.0132 | 1.0000 | no |
| electronics frozen 20000 lstm over dense | -0.0041 | -0.0125 to 0.0044 | 1.0000 | no |
| electronics frozen all sizes lstm over dense | 0.0013 | -0.0037 to 0.0066 | 1.0000 | no |
| electronics frozen gain over dense with 1000 minus 20000 | 0.0077 | -0.0016 to 0.0169 | 1.0000 | no |
| electronics frozen 1000 lstm over linear | 0.0092 | 0.0036 to 0.0146 | 0.1056 | no |
| electronics frozen 5000 lstm over linear | 0.0336 | 0.0235 to 0.0440 | 0.0134 | yes |
| electronics frozen 20000 lstm over linear | 0.0542 | 0.0453 to 0.0628 | 0.0134 | yes |
| electronics frozen all sizes lstm over linear | 0.0323 | 0.0273 to 0.0373 | 0.0134 | yes |
| electronics frozen gain over linear with 1000 minus 20000 | -0.0450 | -0.0552 to -0.0347 | 0.0134 | yes |
| electronics tuned 1000 lstm over dense | 0.0226 | 0.0087 to 0.0371 | 0.0392 | yes |
| electronics tuned 5000 lstm over dense | 0.0008 | -0.0052 to 0.0071 | 1.0000 | no |
| electronics tuned 20000 lstm over dense | 0.0109 | 0.0003 to 0.0214 | 1.0000 | no |
| electronics tuned all sizes lstm over dense | 0.0114 | 0.0068 to 0.0164 | 0.0134 | yes |
| electronics tuned gain over dense with 1000 minus 20000 | 0.0117 | -0.0083 to 0.0349 | 1.0000 | no |
| electronics tuned 1000 lstm over linear | 0.0153 | 0.0034 to 0.0269 | 0.4920 | no |
| electronics tuned 5000 lstm over linear | -0.0049 | -0.0123 to 0.0021 | 1.0000 | no |
| electronics tuned 20000 lstm over linear | 0.0058 | -0.0023 to 0.0166 | 1.0000 | no |
| electronics tuned all sizes lstm over linear | 0.0054 | 0.0016 to 0.0090 | 0.3276 | no |
| electronics tuned gain over linear with 1000 minus 20000 | 0.0095 | -0.0106 to 0.0266 | 1.0000 | no |
| electronics gain over dense frozen minus tuned | -0.0101 | -0.0170 to -0.0036 | 0.1204 | no |
| home frozen 1000 lstm over dense | 0.0003 | -0.0099 to 0.0104 | 1.0000 | no |
| home frozen 5000 lstm over dense | 0.0095 | -0.0003 to 0.0191 | 1.0000 | no |
| home frozen 20000 lstm over dense | 0.0076 | -0.0027 to 0.0185 | 1.0000 | no |
| home frozen all sizes lstm over dense | 0.0058 | 0.0010 to 0.0109 | 0.7409 | no |
| home frozen gain over dense with 1000 minus 20000 | -0.0073 | -0.0233 to 0.0100 | 1.0000 | no |
| home frozen 1000 lstm over linear | 0.0154 | -0.0014 to 0.0290 | 1.0000 | no |
| home frozen 5000 lstm over linear | 0.0410 | 0.0321 to 0.0498 | 0.0134 | yes |
| home frozen 20000 lstm over linear | 0.0643 | 0.0546 to 0.0739 | 0.0134 | yes |
| home frozen all sizes lstm over linear | 0.0402 | 0.0337 to 0.0465 | 0.0134 | yes |
| home frozen gain over linear with 1000 minus 20000 | -0.0489 | -0.0669 to -0.0321 | 0.0134 | yes |
| home tuned 1000 lstm over dense | 0.0330 | 0.0186 to 0.0471 | 0.0134 | yes |
| home tuned 5000 lstm over dense | 0.0048 | -0.0013 to 0.0109 | 1.0000 | no |
| home tuned 20000 lstm over dense | 0.0004 | -0.0079 to 0.0097 | 1.0000 | no |
| home tuned all sizes lstm over dense | 0.0128 | 0.0054 to 0.0204 | 0.0392 | yes |
| home tuned gain over dense with 1000 minus 20000 | 0.0326 | 0.0192 to 0.0458 | 0.0134 | yes |
| home tuned 1000 lstm over linear | 0.0063 | -0.0066 to 0.0210 | 1.0000 | no |
| home tuned 5000 lstm over linear | 0.0076 | 0.0016 to 0.0140 | 0.6879 | no |
| home tuned 20000 lstm over linear | 0.0001 | -0.0067 to 0.0072 | 1.0000 | no |
| home tuned all sizes lstm over linear | 0.0047 | -0.0011 to 0.0105 | 1.0000 | no |
| home tuned gain over linear with 1000 minus 20000 | 0.0062 | -0.0066 to 0.0205 | 1.0000 | no |
| home gain over dense frozen minus tuned | -0.0070 | -0.0167 to 0.0033 | 1.0000 | no |
| fuzzy electronics learned rules over logistic regression | 0.0029 | -0.0021 to 0.0092 | 1.0000 | no |
| fuzzy electronics learned rules over logistic regression with product | 0.0026 | -0.0012 to 0.0068 | 1.0000 | no |
| fuzzy electronics learned rules over hand written rules | 0.0172 | -0.0023 to 0.0344 | 1.0000 | no |
| fuzzy electronics learned rules over average stars | 0.0040 | -0.0150 to 0.0290 | 1.0000 | no |
| fuzzy electronics logistic regression over average stars | 0.0012 | -0.0154 to 0.0219 | 1.0000 | no |
| fuzzy home learned rules over logistic regression | 0.0038 | -0.0028 to 0.0111 | 1.0000 | no |
| fuzzy home learned rules over logistic regression with product | 0.0022 | -0.0041 to 0.0091 | 1.0000 | no |
| fuzzy home learned rules over hand written rules | 0.0213 | 0.0105 to 0.0324 | 0.0470 | yes |
| fuzzy home learned rules over average stars | 0.0029 | -0.0067 to 0.0125 | 1.0000 | no |
| fuzzy home logistic regression over average stars | -0.0010 | -0.0089 to 0.0073 | 1.0000 | no |
| sentiment both tasks over sentiment only | 0.0084 | -0.0037 to 0.0200 | 1.0000 | no |
| sentiment both tasks over tfidf | 0.0549 | 0.0413 to 0.0683 | 0.0134 | yes |
| sentiment both tasks over small model | 0.0415 | 0.0288 to 0.0540 | 0.0134 | yes |
| helpfulness error removed by stars | 0.0032 | 0.0028 to 0.0036 | 0.0134 | yes |
| helpfulness error removed by sharing | -0.0008 | -0.0017 to 0.0002 | 1.0000 | no |
| ranking latest similar users over most popular | 0.0159 | 0.0143 to 0.0175 | 0.0134 | yes |
| ranking latest text added to similar users | 0.0008 | 0.0003 to 0.0013 | 0.0810 | no |
| ranking latest fuzzy score added | 0.0000 | 0.0000 to 0.0000 | 1.0000 | no |
| ranking latest similar users over matrix factorisation | 0.0063 | 0.0052 to 0.0075 | 0.0134 | yes |
| ranking date similar users over most popular | 0.0033 | 0.0014 to 0.0053 | 0.0552 | no |
| ranking date text added to similar users | -0.0002 | -0.0004 to 0.0000 | 1.0000 | no |
| ranking date fuzzy score added | 0.0000 | 0.0000 to 0.0000 | 1.0000 | no |
| ranking date similar users over matrix factorisation | 0.0015 | -0.0001 to 0.0031 | 1.0000 | no |
| search top 10 by meaning over keyword | 0.2295 | 0.1148 to 0.3443 | 0.0134 | yes |
| answers changed by highlighted over random words | 0.3960 | 0.3459 to 0.4461 | 0.0134 | yes |
