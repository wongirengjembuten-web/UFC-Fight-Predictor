import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


result = pd.read_csv("Fight_Result.csv")

print("Before dropping:", result.shape)

# Remove fights with no real winner
result = result[~result["result"].isin(["nc", "d"])].copy()

print("After dropping nc/d:", result.shape)

result["result"] = result["result"].astype(int)

# Sanity check
print(result["result"].dtype)

Fighter = pd.read_csv("Fighter cleaned.csv")

Fighter = Fighter.set_index("fighter_id")

print(Fighter.shape)
print(result.shape)

total_fights = Fighter["fighter_wins"] + Fighter["fighter_losses"] + Fighter["fighter_draws"]
Fighter["winrate"] = Fighter["fighter_wins"] / total_fights.replace(0,np.nan)
Fighter["winrate"] = Fighter["winrate"].fillna(0)
print(Fighter[["fighter_name", "fighter_wins", "fighter_losses", "winrate"]].head())



DIFF_COLS = [
    "fighter_height_cm",
    "fighter_reach_cm",
    "fighter_slpm",
    "fighter_str_acc_%",
    "fighter_sapm",
    "fighter_str_def_%",
    "fighter_td_avg",
    "fighter_td_acc_%",
    "fighter_td_def_%",
    "fighter_sub_avg",
    "winrate",
]


def fight_row(f1_id, f2_id, Fighter):
    if f1_id not in Fighter.index or f2_id not in Fighter.index:
        return None

    f1 = Fighter.loc[f1_id]
    f2 = Fighter.loc[f2_id]

    row = {"f1_id":f1_id ,"f2":f2_id}

    for col in DIFF_COLS :
        row[col + "Diff"] = f1[col] - f2[col]

    row["same stance"] = 1 if f1["fighter_stance"] == f2["fighter_stance"] else 0

    return row

test = fight_row(result.iloc[0]["f1_id"],result.iloc[0]["f2_id"],Fighter)
print(test)


rows = []
skipped = 0

for _,fight in result.iterrows():
    row = fight_row(fight["f1_id"],fight["f2_id"],Fighter)

    if row is None:
        skipped += 1
        continue

    row["target"] = 1 if fight["result"] == fight["f1_id"] else 0
    rows.append(row)

training_data = pd.DataFrame(rows)
print(training_data.shape)
print(training_data.head())

print(training_data.isnull().sum())
print(training_data["target"].value_counts(normalize=True))

# Save it — this is your final ML-ready dataset
training_data.to_csv("training_data.csv", index=False)