import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="AI Sentence Completion", page_icon="✍️", layout="wide")

@st.cache_resource
def load_assets():
    model = load_model("lstm_model.h5")
    with open("tokenizer(2).pickle", "rb") as f:
        tokenizer = pickle.load(f)
    with open("max_len(2).pickle", "rb") as f:
        max_len = pickle.load(f)
    return model, tokenizer, max_len

model, tokenizer, max_len = load_assets()
index_word = {v: k for k, v in tokenizer.word_index.items()}

def predict_next_words(seed_text, num_words=5):
    generated_words = []
    text = seed_text
    for _ in range(num_words):
        token_list = tokenizer.texts_to_sequences([text])[0]
        token_list = pad_sequences([token_list], maxlen=max_len - 1, padding="pre")
        predicted = model.predict(token_list, verbose=0)
        predicted_word_index = np.argmax(predicted)
        next_word = index_word.get(predicted_word_index, "")
        if not next_word:
            break
        generated_words.append(next_word)
        text += " " + next_word
    return " ".join(generated_words)

st.title("🧠 AI Sentence Completion")
user_input = st.text_area("Enter a sentence")
num_words = st.slider("Words to Generate", 1, 20, 5)

if st.button("Generate Completion"):
    prediction = predict_next_words(user_input, num_words)
    st.write(user_input + " " + prediction)
