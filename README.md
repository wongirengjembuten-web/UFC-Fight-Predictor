# UFC Fight Predictor

A machine learning project that predicts UFC fight outcomes using fighter statistics and historical fight results. Pick any two fighters and get a predicted winner with a confidence score.

## What it does

Given two UFC fighters, this project predicts who is more likely to win and shows a confidence percentage, based on career stats like reach, striking accuracy, takedown defense, and win rate. It includes a simple web app where you can select two fighters from a dropdown and get an instant prediction.

## How it works

1. **Data Cleaning** — Merged fighter profile data with historical fight results. Handled missing reach values by filling with the division average rather than a single global average. Removed fights with no decisive winner (draws and no-contests) since they can't be used as training labels.

2. **Feature Engineering** — Converted fighter-level data into fight-level data. For every historical fight, computed the statistical difference between the two fighters (reach_diff, win_rate_diff, striking accuracy diff, takedown diff, etc.) rather than feeding the model raw individual stats.

3. **Model Training** — Trained and compared two models: Logistic Regression and Random Forest. Identified and corrected a class imbalance (~64% of fights won by the first-listed fighter) using `class_weight="balanced"`.

4. **Prediction** — Built a `predict_fight(name_a, name_b)` function that looks up two fighters by name, computes the same features used in training, and returns a predicted winner with a confidence score. Wrapped this in a Streamlit web app for an interactive demo.

## Results

| Model | Accuracy | Notes |
|---|---|---|
| Logistic Regression | 70.6% | Higher accuracy, but biased toward the majority class |
| Logistic Regression (balanced) | 67.9% | More even performance across both outcomes |
| Random Forest (balanced) | ~70%+ | See notebook for full classification report |
| Baseline (always pick favorite) | 64% | What you'd get by guessing the majority class every time |

All models beat the 64% baseline, confirming the engineered features (especially `win_rate_diff` and `reach_diff`) carry real predictive signal rather than the model just exploiting the class imbalance.

## Tech stack

Python, pandas, NumPy, scikit-learn, Streamlit, matplotlib

## Known limitations

- **Career averages, not matchup-specific.** The model uses each fighter's overall career stats. It doesn't account for stylistic matchups — e.g. a fighter who performs worse specifically against southpaws or wrestlers regardless of their overall record.
- **Class imbalance.** Roughly 64% of fights in the dataset were won by the fighter listed first. This was addressed with `class_weight="balanced"`, which improves fairness across both outcomes at a small cost to raw accuracy.
- **No in-fight statistics used.** Deliberately excluded stats generated *during* a fight (strikes landed in that specific fight, etc.) to avoid data leakage, since those wouldn't be available before a real future fight. This limits the model to pre-fight, career-level signals only.
- **Upsets are expected, not a bug.** Combat sports have a high baseline rate of unpredictability — even professional sportsbooks are wrong roughly 30% of the time on favorites. A model that's right more often than not (and more often than a coin flip) is the realistic goal here, not perfect prediction.

## How to run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```
├── Fighter_cleaned.csv        # Cleaned fighter profile data
├── Fight_Result.csv           # Historical fight results
├── training_data.csv          # Engineered fight-level features
├── Model_Training.py          # Data loading, feature engineering, model training, app
└── README.md
```
Update 1.1
- we added clustering for Fighting Style in 2 Cluster (Striker,Grappler)
Result:
The Model Accuracy slightly drop by 0.7% in A conclusion of both fighting style isnt making a noticeable Difrences in Model Accuracy
we Also find that Data wer fully contain the Fighter whole statistic (All in Fight data only Recorded on UFC)



