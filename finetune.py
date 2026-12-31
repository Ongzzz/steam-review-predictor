
from ast import arg

from idna import valid_contexto
import pandas as pd
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
from datasets import Dataset

df = pd.read_csv("steam_reviews.csv").dropna(subset=["review"])

df = df[df["review"].str.strip() != ""]


rank = df.groupby("app_id")["created"].rank(pct= True, method="first")
train = df[rank <= 0.70].drop_duplicates(subset=["review", "recommended"])
val = df[(rank > 0.70) & (rank <= 0.85)]
test = df[rank > 0.85]


modelId = "distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(modelId)
model = AutoModelForSequenceClassification.from_pretrained(modelId, num_labels = 2)

def prepare(data):
    data = data[["review", "recommended"]].rename(columns= {"recommended": "labels"})
    ds = Dataset.from_pandas(data, preserve_index=False)
    return ds.map(lambda b: tok(b["review"], truncation = True, max_length = 512), 
                  batched=True, remove_columns=["review"])

def metrics(pred):
    return {"macro_f1": f1_score(pred.label_ids, pred.predictions.argmax(-1), average = "macro")}


args = TrainingArguments(output_dir="out", learning_rate=2e-5, per_device_train_batch_size=32,
                         num_train_epochs=3, weight_decay=0.01, eval_strategy = "epoch", logging_strategy="epoch",
                         save_strategy="epoch", load_best_model_at_end=True, fp16=True,
                         metric_for_best_model="macro_f1", report_to="none")


trainer = Trainer(model = model, args= args, train_dataset=prepare(train),
                  eval_dataset=prepare(val), processing_class=tok, 
                  compute_metrics= metrics)

trainer.train()