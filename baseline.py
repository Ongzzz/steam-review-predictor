import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("steam-review")

FINAL = False

df = pd.read_csv("steam_reviews.csv").dropna(subset=["review"])

df = df[df["review"].str.strip() != ""]

print(df.head())

rank = df.groupby("app_id")["created"].rank(pct= True, method="first")
train = df[rank <= 0.70].drop_duplicates(subset=["review", "recommended"])
val = df[(rank > 0.70) & (rank <= 0.85)]
test = df[rank > 0.85]

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=5),
    LogisticRegression(C=3,max_iter=1000, class_weight="balanced")
)

model.fit(train["review"], train["recommended"])

params = model.get_params()
keys = ["tfidfvectorizer__ngram_range", "tfidfvectorizer__min_df",
            "logisticregression__C", "logisticregression__max_iter",
            "logisticregression__class_weight"]


with mlflow.start_run(run_name="tfidf-logreg"):
    mlflow.log_params({ k:params[k] for k in keys})
    mlflow.log_param("train_rows", len(train))
    
    pred = model.predict(val["review"])
    mlflow.log_metric("val_macro_f1", f1_score(val["recommended"], pred, average="macro"))
    mlflow.log_metric("val_accuracy", accuracy_score(val["recommended"], pred))
    mlflow.sklearn.log_model(model, name="model")

    if FINAL:
        test_pred = model.predict(test["review"])
        mlflow.log_metric("test_macro_f1", f1_score(test["recommended"], test_pred, average="macro"))
        mlflow.log_metric("test_accuracy", accuracy_score(test["recommended"], test_pred))


print(classification_report(val["recommended"], pred, digits=3))

errors = val.assign(pred = pred)
errors = errors[errors["pred"] != errors["recommended"]]
errors.to_csv("errors_v2.csv", index=False)

if FINAL:
    print(classification_report(test["recommended"], model.predict(test["review"]), digits=3))
