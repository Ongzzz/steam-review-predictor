from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from transformers import pipeline

app = FastAPI(
    title="Steam Review Recommendation API",
    description=(
        "Predicts whether a player recommends a game from the text of an "
        "English Steam review, using a fine-tuned DistilBERT model. "
        "Sarcasm, mixed opinions and numeric ratings may be misclassified."
    ),
    version="1.0.0",
)

clf = pipeline("text-classification", model="QP8855445/steam-distilbert")

class Review(BaseModel):
    text: str = Field(min_length=1, max_length=8000, 
                      examples=["A masterpiece held back by occasional crashes"])

@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse("/docs")

@app.post("/predict", summary= "Predict recommendation")
def predict(r: Review):

    """Returns whether the review recommends the game, with the model's score
        for that prediction (0.5 to 1.0). Only the first 512 tokens are read."""
    
    out = clf(r.text, truncation=True, max_length=512)[0]
    return {"recommended": out["label"] == "LABEL_1", "score": out["score"]}

    