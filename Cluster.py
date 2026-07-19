from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,accuracy_score,classification_report,r2_score
from sklearn.ensemble import RandomForestClassifier
import numpy as np






def cleaning():
    df = pd.read_csv("ufc_fighters_avg.csv")
    df = df.drop_duplicates()
    df.avg_ctrl_time = df.avg_ctrl_time.fillna(0)
    df = df.drop(columns=["fighter_dob","fighter_weight_lbs"])
    df["Striking/defend ratio"] = df["avg_sig_strikes"] / (df["avg_grounds"] + df["avg_sig_strikes"])
    df["Striking/defend ratio atts"] = df["avg_sig_strike_atts"] / (df["avg_ground_atts"] + df["avg_sig_strike_atts"])
    df["Striking/td ratio atts"] = df["avg_tot_strike_atts"] / (df["avg_takedown_atts"] + df["avg_tot_strike_atts"])
    df["Striking/td ratio "] = df["avg_tot_strikes"] / (df["avg_takedowns"] + df["avg_tot_strikes"])
    df = df.dropna(subset=["Striking/defend ratio atts"])
    df = df.dropna(subset=["Striking/defend ratio"])
    df = df.dropna(subset=["Striking/td ratio "])
    df = df.dropna(subset=["Striking/td ratio atts"])
    

    return df



df = cleaning()

print(df.info())

scaler = StandardScaler()
scaled_feature = scaler.fit_transform(df[[
    "fighter_str_acc_%",
    "Striking/defend ratio atts",
    "Striking/defend ratio",
    "Striking/td ratio ",
    "Striking/td ratio atts",
    "avg_ctrl_time",
    "avg_submissions",    
    "fighter_td_acc_%"]]) 


kmean = KMeans(n_clusters=2, random_state=42)
predict = kmean.fit_predict(scaled_feature)

df['Grappler/Striker'] = predict

print(df['Grappler/Striker'].value_counts())

print(df[df["fighter_name"] == "Justin Gaethje"])
print(df[df["fighter_name"] == "Max Holloway"])
print(df[df["fighter_name"] == "Conor McGregor"])
print(df[df["fighter_name"] == "Gilbert Burns"])
print(df[df["fighter_name"] == "Daniel Cormier"])
print(df[df["fighter_name"] == "Islam Makhachev"])

print(df.head(30))





