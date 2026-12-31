import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Steam Review Predictor", page_icon="🎮")
st.write("Type a review and the model guesses whether the player recommends the game.")

@st.cache_resource
def load():
    return pipeline("text-classification", model="QP8855445/steam-distilbert")


st.title("Would this player recommend the game?")
text = st.text_area("Write a Steam review (English)", max_chars=8000)

if len(text) > 2000:
    st.info("Long review: only the first part (about 512 tokens) is used.")
    
if st.button("Predict") and text.strip():
    r = load()(text, truncation=True, max_length=512)[0]
    label = "Recommended" if r["label"] == "LABEL_1" else "Not recommended"
    st.subheader(label)
    st.caption(f"Model score: {r['score']:.0%}. It can be wrong, especially with sarcasm.")