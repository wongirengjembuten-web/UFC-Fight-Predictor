import pandas as pd
import numpy as np
import matplotlib as plt



def Cleaning():
    df = pd.read_csv("Fighter.csv")
    df = df.drop(columns=["fighter_url","fighter_dob"])
    df.fighter_stance = df.fighter_stance.fillna("Mix")
    df = df.dropna(subset=["fighter_weight_lbs","fighter_height_cm"])
    

    return df

df = Cleaning()
def get_division(weight):
    if weight <= 115:  return "Strawweight"
    elif weight <= 125: return "Flyweight"
    elif weight <= 135: return "Bantamweight"
    elif weight <= 145: return "Featherweight"
    elif weight <= 155: return "Lightweight"
    elif weight <= 170: return "Welterweight"
    elif weight <= 185: return "Middleweight"
    elif weight <= 205: return "Light Heavyweight"
    else:               return "Heavyweight"

df["division"] = df["fighter_weight_lbs"].apply(get_division)


div_average = df.groupby("division")["fighter_reach_cm"].mean()

df["fighter_reach_cm"] = df.apply(
    lambda row : div_average[row["division"]]
    if pd.isna(row["fighter_reach_cm"]) 
    else row["fighter_reach_cm"],axis=1
)


print(df.info())

df.to_csv("Fighter cleaned.csv")