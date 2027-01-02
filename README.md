# Steam Review Recommendation Predictor

Predicts from the text of an English Steam review whether the player recommends the game.

## Results (test set: newest 15% of each game's reviews)

| Model | Macro F1 | Accuracy |
|---|---|---|
| TF-IDF + logistic regression (baseline) | 0.890 | 0.894 |
| **DistilBERT (deployed)** | **0.911** | **0.914** |


## Games
Assassin's Creed Valhalla, Watch Dogs: Legion, Dragon's Dogma 2,
Borderlands 4, Battlefield 6, Call of Duty: Modern Warfare 4, EA Sports FC 27,
Starfield and Planet Zoo 2.

## Limitations
English only. Sarcasm and mixed opinions are often misclassified.

## Link
Demo: https://steam-review-predictor-z9zdhtaawzylgcuvj42smm.streamlit.app/