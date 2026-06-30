import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def Cleaning_Phase1(): 
    df = pd.read_csv("ufc-fighters-statistics.csv")
    df = df.drop_duplicates(["name"])
    df.stance = df.stance.fillna("Mix")
    df  =  df.drop(columns=["date_of_birth","nickname"])
    df = df.dropna(subset="weight_in_kg")
    return df

df = Cleaning_Phase1()


def Division():
    Strawweight = df[df["weight_in_kg"].between(51,53.5)]
    mean_straw = np.mean(Strawweight.reach_in_cm)
    Strawweight.reach_in_cm = Strawweight.reach_in_cm.fillna(mean_straw)

    Flyweight = df[  df["weight_in_kg"].between(55,58.5)]
    mean_Fly = np.mean(Flyweight.reach_in_cm)
    Flyweight.reach_in_cm = Flyweight.reach_in_cm.fillna(mean_Fly)

    Bantamweight = df[  df["weight_in_kg"].between(59,63.5)]
    mean_Bantam = np.mean(Bantamweight.reach_in_cm)
    Bantamweight.reach_in_cm = Bantamweight.reach_in_cm.fillna(mean_Bantam)

    Featherweight = df[  df["weight_in_kg"].between(64,67.5)]
    mean_Feather = np.mean(Featherweight.reach_in_cm)
    Featherweight.reach_in_cm = Featherweight.reach_in_cm.fillna(mean_Feather)

    Lightweight = df[  df["weight_in_kg"].between(68,72.5)]
    mean_Light = np.mean(Lightweight.reach_in_cm)
    Lightweight.reach_in_cm = Lightweight.reach_in_cm.fillna(mean_Light)

    Welterweight = df[  df["weight_in_kg"].between(75,80.5)]
    mean_Welter = np.mean(Welterweight.reach_in_cm)
    Welterweight.reach_in_cm = Welterweight.reach_in_cm.fillna(mean_Welter)

    Middleweight = df[  df["weight_in_kg"].between(81,88.5)]
    mean_Middle = np.mean(Middleweight.reach_in_cm)
    Middleweight.reach_in_cm = Middleweight.reach_in_cm.fillna(mean_Middle)

    Lightheavyweight = df[  df["weight_in_kg"].between(89,99.5)]
    mean_Lightheavy = np.mean(Lightheavyweight.reach_in_cm)
    Lightheavyweight.reach_in_cm = Lightheavyweight.reach_in_cm.fillna(mean_Lightheavy)


    Heavyweight = df[ df["weight_in_kg"] >= 100]
    mean_Heavy = np.mean(Heavyweight.reach_in_cm)
    Heavyweight.reach_in_cm = Heavyweight.reach_in_cm.fillna(mean_Heavy)


    return Strawweight,Flyweight,Bantamweight,Featherweight,Lightweight,Welterweight,Middleweight,Lightheavyweight,Heavyweight

Strawweight, Flyweight, Bantamweight, Featherweight, Lightweight, Welterweight, Middleweight, Lightheavyweight, Heavyweight = Division()


Welterweight.to_csv("Welterweight.csv")
Middleweight.to_csv("Middleweight.csv")
Lightheavyweight.to_csv("LightHeavyweight.csv")
Heavyweight.to_csv("Heavyweight.csv")




