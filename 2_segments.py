"""Compare the fraud rate across transaction segments.

Run:     python3 2_segments.py
Input:   data/transactions.csv
Output:  output/segments.csv, segments.png
"""
import os

import pandas as pd

from chart import draw

DATA = "data/transactions.csv"
REPEAT_WINDOW = pd.Timedelta(minutes=10)
FRANCE = 250                                       # ISO country code of the acquirer


def repeat_use(df):
    """True if the same card was used less than 10 minutes before this transaction."""
    ordered = df.sort_values(["NUM_CARTE", "time"], kind="stable")
    gap = ordered.groupby("NUM_CARTE")["time"].diff()
    return (gap < REPEAT_WINDOW).reindex(df.index)


def segments(df):
    night = df["time"].dt.hour < 6
    repeat = repeat_use(df)
    return {
        "Online without 3-D Secure": df["INDICATEUR_3DS"] == "VAD",
        "Online with 3-D Secure": df["INDICATEUR_3DS"] == "VADS",
        "Card present": df["TYPE_TRX"] == "PAI",
        "Foreign acquirer": df["PAYS_ACQUEREUR"] != FRANCE,
        "Domestic acquirer": df["PAYS_ACQUEREUR"] == FRANCE,
        "Digital goods merchant": df["MCC"].between(5815, 5818),
        "Card used again within 10 minutes": repeat,
        "No use in the last 10 minutes": ~repeat,
        "Night, 00:00 to 05:59": night,
        "Day": ~night,
    }


if __name__ == "__main__":
    os.makedirs("output", exist_ok=True)
    df = pd.read_csv(DATA)
    df["time"] = pd.to_datetime(df["DATE_HEURE"], dayfirst=True, format="mixed")
    fraud = df["FRAUDE"].astype(int)
    rows = [{"segment": name, "transactions": int(mask.sum()), "frauds": int(fraud[mask].sum())}
            for name, mask in segments(df).items()]
    table = pd.DataFrame(rows)
    table["fraud_rate"] = (table["frauds"] / table["transactions"]).round(4)
    table["times_average"] = (table["frauds"] / table["transactions"] / fraud.mean()).round(1)
    table.to_csv("output/segments.csv", index=False)
    draw(table, fraud.mean())
    print(table.to_string(index=False))
