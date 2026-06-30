import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,accuracy_score,classification_report,r2_score
from sklearn.ensemble import RandomForestClassifier
import streamlit as st

df = pd.read_csv(r"D:\Coding\Project 8\training_data.csv")
Fighter = pd.read_csv(r"D:\Coding\Project 8\Fighter cleaned.csv")
total_fights = Fighter["fighter_wins"] + Fighter["fighter_losses"] + Fighter["fighter_draws"]
Fighter["winrate"] = Fighter["fighter_wins"] / total_fights.replace(0, pd.NA)
Fighter["winrate"] = Fighter["winrate"].fillna(0)

X = df.drop(columns=["target","f1_id","f2"])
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

    input_row = pd.DataFrame([features])[X.columns]

    prediction = model.predict(input_row)[0]
    probability = model.predict_proba(input_row)[0]

    winner = name_a if prediction == 1 else name_b
    confidence = max(probability)
    
    print(f"{winner} wins! (Confidence: {confidence:.1%})")
    return winner ,confidence

#prediction = model.predict(X_test)
#accuracy = accuracy_score(y_test,prediction)


#print(f"Accuracy: {accuracy:.2%}")

#print(confusion_matrix(y_test,prediction))
#print(classification_report(y_test,prediction))


print("UFC FN: Fiziev vs Torres")


#predict_fight("Tahir Abdullayev","Jefferson Nascimento",Fighter,model)
#predict_fight("Bekzat Almakhan","Jean Matsumoto",Fighter,model)
#predict_fight("Daniil Donchenko","Theodor Berggren",Fighter,model)
#predict_fight("Kaan Ofli","Javier Reyes",Fighter,model)
#predict_fight("Nursulton Ruziboev","Andrey Pulyaev",Fighter,model)
#predict_fight("Abdulrakhman Yakhyaev","Julius Walker",Fighter,model)
#predict_fight("Farman Hasanov","Eric Nolan",Fighter,model)
#predict_fight("Abus Magomedov","Michal Oleksiejczuk",Fighter,model)
#predict_fight("Ikram Aliskerov","Brunno Ferreira",Fighter,model)
#predict_fight("Nazim Sadykhov","Matheus Camilo",Fighter,model)
#predict_fight("Assu Almabayev","Charles Johnson",Fighter,model)
#predict_fight("Shara Magomedov","Michel Pereira",Fighter,model)
#predict_fight("Rafael Fiziev","Manuel Torres",Fighter,model)

st.title("UFC Fight Predictor")


name_a  = st.selectbox("Choose Fighter 1",Fighter["fighter_name"])
name_b  = st.selectbox("Choose Fighter 2",Fighter["fighter_name"])

if st.button("Predict"):
    if name_a == name_b:
        st.error("Fighter cant be same")
    else:
        winner,confidence = predict_fight(name_a,name_b)
        st.success(f'{winner} confidence: {confidence:.1%}')


