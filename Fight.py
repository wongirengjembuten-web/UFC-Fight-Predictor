import pandas as pd
import numpy as np
import matplotlib.pyplot as plt



def Cleaning():
    df = pd.read_csv("Fight.csv")
    df = df.drop(columns=["fights_url","event_url"])
    df.f1_ctrl_time = df.f1_ctrl_time.fillna(0)
    df.f2_ctrl_time = df.f2_ctrl_time.fillna(0)
    df = df.dropna(subset=["f2_age_during","f1_age_during","f2_height_cm"]) 
    return df

df = Cleaning()

df.to_csv("Fight_Result.csv")