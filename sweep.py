import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("steam-review")

df = pd.read_csv("steam_reviews.csv").dropna(subset=["review"])

df = df[df["review"].str.strip() != ""]

rank = df.groupby("app_id")["created"].rank(pct= True, method="first")
train = df[rank <= 0.70].drop_duplicates(subset=["review", "recommended"])
val = df[(rank > 0.70) & (rank <= 0.85)]
test = df[rank > 0.85]

for C in [3, 5, 10]:
    for min_df in [5,10,20]:
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1,2), min_df = min_df),
            LogisticRegression(C=C, max_iter=1000, class_weight="balanced"))
        model.fit(train["review"], train["recommended"])
        pred = model.predict(val["review"])

        with mlflow.start_run(run_name=f"C{C}-mindf{min_df}"):
            mlflow.log_params({"C": C, "min_df": min_df, "train_row": len(train)})
            mlflow.log_metric("val_macro_f1", f1_score(val["recommended"], pred, average="macro"))
            mlflow.log_metric("val_accuracy", accuracy_score(val["recommended"], pred))
