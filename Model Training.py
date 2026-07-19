import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,accuracy_score,classification_report,r2_score
from sklearn.ensemble import RandomForestClassifier
import streamlit as st
from sklearn.preprocessing import StandardScaler



df = pd.read_csv(r"D:\Coding\Project 8\training_data.csv")
Fighter = pd.read_csv(r"D:\Coding\Project 8\Fighter cleaned.csv")
total_fights = Fighter["fighter_wins"] + Fighter["fighter_losses"] + Fighter["fighter_draws"]
Fighter["winrate"] = Fighter["fighter_wins"] / total_fights.replace(0, pd.NA)
Fighter["winrate"] = Fighter["winrate"].fillna(0)

def cleaning_cluster():
    df = pd.read_csv(r"D:\Coding\Project 8\ufc_fighters_avg.csv")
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



df_cluster = cleaning_cluster()

print(df_cluster.info())

scaler = StandardScaler()
scaled_feature = scaler.fit_transform(df_cluster[[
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

df_cluster['f1_style'] = predict
df1 = df_cluster[["fighter_id",'f1_style']]
df = pd.merge(df,df1,left_on="f1_id",right_on="fighter_id",how='inner')

df_cluster["f2_style"] = predict
df2 = df_cluster[["fighter_id","f2_style"]]
df = pd.merge(df,df2,left_on="f2",right_on="fighter_id",how='inner')

df_cluster["style"] = predict
df3 = df_cluster[["fighter_id","style"]]
Fighter = pd.merge(Fighter,df3,left_on="fighter_id",right_on="fighter_id",how='inner')





print(df.info())
print(Fighter.head(30))






X = df.drop(columns=["target","f1_id","f2","fighter_id_x","fighter_id_y"])
y = df["target"]

print("feature shape :", X.shape)
print("Target  :", y.shape)
print(X.columns.tolist())


X_train,X_test,y_train,y_test = train_test_split(
    X,y ,test_size=0.2,random_state=42 
)

print("Training fights:", X_train.shape[0])
print("Test fights:", X_test.shape[0])

model = RandomForestClassifier(n_estimators=200, class_weight="balanced",random_state=42)
model.fit(X_train,y_train)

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


def predict_fight(name_a,name_b):

    a_row = Fighter[Fighter["fighter_name"] == name_a]
    b_row = Fighter[Fighter["fighter_name"] == name_b]

    if a_row.empty:
        print("fighter not found")
        return
    if b_row.empty:
        print("fighter not found")
        return

    a = a_row.iloc[0]
    b = b_row.iloc[0]
    
    features = {}
    for col in DIFF_COLS:
        features[col + "Diff"] = a[col] - b[col]
    features["same stance"] = 1 if a["fighter_stance"] == b["fighter_stance"] else 0
    features["f1_style"] = a["style"] 
    features["f2_style"] = b["style"] 

    input_row = pd.DataFrame([features])[X.columns]

    prediction = model.predict(input_row)[0]
    probability = model.predict_proba(input_row)[0]

    winner = name_a if prediction == 1 else name_b
    confidence = max(probability)
    
    
    print(f"{winner} wins! (Confidence: {confidence:.1%})")

    return winner ,confidence

prediction = model.predict(X_test)
accuracy = accuracy_score(y_test,prediction)


print(f"Accuracy: {accuracy:.2%}")

print(confusion_matrix(y_test,prediction))
print(classification_report(y_test,prediction))



print(model.feature_importances_)





def stile(winner):
    winner_style = Fighter[Fighter["fighter_name"] == winner ]
    winning = winner_style.iloc[0]
    style = ["striker","Grappler","Unknown"]
    if winning["style"] == 0 :
        return style[0]
    elif winning["style"] == 1 :
        return style[1]
    else: 
        return style[2]

    
    


st.title("UFC Fight Predictor")


name_a  = st.selectbox("Choose Fighter 1",Fighter["fighter_name"])
name_b  = st.selectbox("Choose Fighter 2",Fighter["fighter_name"])



if st.button("Predict"):
    if name_a == name_b:
        st.error("Fighter cant be same")
    else:
        winner,confidence = predict_fight(name_a,name_b)
        st.success(f'{winner} confidence: {confidence:.1%} style: {stile(winner)}')


