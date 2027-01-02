# Steam Review Recommendation Predictor

Predicts from the text of an English Steam review whether the player recommends the game.

**Live demo:** https://steam-review-predictor-z9zdhtaawzylgcuvj42smm.streamlit.app/

**Model:** https://huggingface.co/QP8855445/steam-distilbert

## Results (test set: newest 15% of each game's reviews)

| Model | Macro F1 | Accuracy |
|---|---|---|
| TF-IDF + logistic regression (baseline) | 0.890 | 0.894 |
| **DistilBERT (deployed)** | **0.911** | **0.914** |

The baseline was tuned over `C` and `min_df` and tracked with MLflow.
DistilBERT uses near-default settings.

## Run the API with Docker

```bash
docker build -t steam-review-api .
docker run --rm -p 8000:8000 steam-review-api
```

Then open http://localhost:8000/docs.

## Games
Assassin's Creed Valhalla, Watch Dogs: Legion, Dragon's Dogma 2,
Borderlands 4, Battlefield 6, Call of Duty: Modern Warfare 4, EA Sports FC 27,
Starfield and Planet Zoo 2.

## Limitations
English only. Sarcasm, mixed opinions and numeric ratings (such as "6/10")
are often misclassified.