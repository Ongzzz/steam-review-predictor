import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer



df = pd.read_csv("steam_reviews.csv").dropna(subset=["review"])

df = df[df["review"].str.strip() != ""]

print(df.head())

rank = df.groupby("app_id")["created"].rank(pct= True, method="first")
train = df[rank <= 0.70].drop_duplicates(subset=["review", "recommended"])
val = df[(rank > 0.70) & (rank <= 0.85)]
test = df[rank > 0.85]

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=3),
    LogisticRegression(max_iter=1000, class_weight="balanced")
)

model.fit(train["review"], train["recommended"])
print(classification_report(val["recommended"], model.predict(val["review"]), digits=3))

errors = val.assign(pred = model.predict(val["review"]))
errors = errors[errors["pred"] != errors["recommended"]]
errors.to_csv("errors_v2.csv", index=False)

print(classification_report(test["recommended"], model.predict(test["review"]), digits=3))