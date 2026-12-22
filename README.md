# Card fraud analysis

Which card transactions are most likely to be fraud? This project analyses 78,768 anonymised card transactions, of which 939 are fraud. The first part compares fraud rates across segments. The second part trains models that rank transactions for review.

**Result:** when a card is used again within 10 minutes, 7.0% of the transactions are fraud, against 1.1% otherwise. The best model reaches an AUC of 0.834, and 0.820 on cards it has never seen.

![Fraud rate by transaction segment](segments.png)

## Why accuracy says nothing here

Only 1.19% of the transactions are fraud. A rule that approves everything is right 98.8% of the time and stops nothing. I therefore rank the models by AUC, which measures how well a model places frauds above normal transactions.

## Where the fraud is

| Segment | Transactions | Frauds | Fraud rate | Times average |
|---|---|---|---|---|
| Card used again within 10 minutes | 1,565 | 110 | 7.0% | 5.9 |
| Digital goods merchant | 1,849 | 129 | 7.0% | 5.9 |
| Online without 3-D Secure | 12,746 | 588 | 4.6% | 3.9 |
| Foreign acquirer | 10,337 | 467 | 4.5% | 3.8 |
| Night, 00:00 to 05:59 | 3,760 | 100 | 2.7% | 2.2 |
| Online with 3-D Secure | 9,925 | 129 | 1.3% | 1.1 |
| Card present | 49,951 | 205 | 0.4% | 0.3 |

- **3-D Secure separates online risk.** Online payments without this authentication step have 3.5 times the fraud rate of payments with it. They hold 63% of all frauds.
- **Fast reuse of a card is a warning sign.** A simple rule on time between transactions flags a group with almost six times the average risk.
- **The segments overlap.** A payment at night to a foreign digital merchant counts in several rows, so the rates do not add up.

## Model results

Five-fold cross-validation. A model never scores a transaction it was trained on.

| Model | AUC | Frauds found in the top 1% |
|---|---|---|
| Logistic regression | 0.801 | 15.7% |
| **Gradient boosting** | **0.834** | **25.2%** |
| AdaBoost | 0.771 | 32.8% |
| Neural network | 0.790 | 21.2% |
| **Gradient boosting, unseen cards** | **0.820** | **14.6%** |
| AdaBoost, unseen cards | 0.677 | 8.1% |

The last column assumes a team that reviews only the 1% of transactions with the highest score.

**The last two rows are the stricter test.** In the first four rows, transactions from the same card appear in both training and test data. In the last two, each card stays in one fold, so the model meets only new cards.

AdaBoost finds the most frauds in the top 1% on the random split, but its AUC falls from 0.771 to 0.677 on new cards. Gradient boosting holds at 0.820, so I choose that model. Its share of frauds in the top 1% still falls from 25.2% to 14.6%, which shows how much a random split flatters the result.

The model relies most on 3-D Secure status, then on the amount and the customer's age field. Full list: `output/feature_importance.csv`.

## What I would do with this

1. Require 3-D Secure for more online payments, starting with digital goods and foreign acquirers.
2. Add a rule that flags a card used twice within 10 minutes, and test how many good customers it stops.
3. Use the model to order the review queue, not to block payments automatically.

## Run the project

The data is not included. The scripts expect `data/transactions.csv` with these columns:

| Column | Meaning |
|---|---|
| `DATE_HEURE` | Date and time, day first |
| `NUM_CARTE` | Card number code |
| `TYPE_TRX` | Transaction type, `PAI` = card present |
| `INDICATEUR_3DS` | `VADS` = online with 3-D Secure, `VAD` = online without, empty = not online |
| `MONTANT`, `DEVISE` | Amount and currency code |
| `MCC` | Merchant category code |
| `ID_ACCEPTEUR`, `RAISON_SOCIALE` | Merchant codes |
| `ID_ACQUEREUR`, `PAYS_ACQUEREUR` | Acquirer code and country code |
| `AGE_PARTENAIRE` | Customer age field |
| `FRAUDE` | 1 = fraud |

```bash
pip install -r requirements.txt
python3 1_model.py
python3 2_segments.py
```

## Limitations

- The fraud rates describe this sample. They do not show the rate in all card payments.
- The findings are associations, not proof of cause.
- The folds are random in time. A production test would train on earlier months and test on later ones.
- Feature importance is measured on the training data, so it shows what the model uses, not what works on new cards.
- The models read merchant and country codes as numbers, which is a simplification.

## About

Danny Nguyen, BSc Finance. [LinkedIn](https://www.linkedin.com/in/ngdanny03)

I used Gen AI to help write the code.
