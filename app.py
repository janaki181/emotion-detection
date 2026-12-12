import pickle
import re
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "lstm_model_3_epoch.keras"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pkl"
LABEL_ENCODER_PATH = BASE_DIR / "label_encoder.pkl"
MAX_LENGTH = 66

EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F900-\U0001F9FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)


@st.cache_resource
def load_assets():
    missing = [
        path.name
        for path in (MODEL_PATH, TOKENIZER_PATH, LABEL_ENCODER_PATH)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Required model assets are missing: " + ", ".join(missing)
        )

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with TOKENIZER_PATH.open("rb") as file:
        tokenizer = pickle.load(file)
    with LABEL_ENCODER_PATH.open("rb") as file:
        label_encoder = pickle.load(file)
    return model, tokenizer, label_encoder


def clean_text(text: str) -> str:
    text = text.lower()
    text = EMOJI_PATTERN.sub(" ", text)
    text = re.sub(r"[^a-z0-9 ]", "\ufffd", text)
    return re.sub(r"\s+", " ", text).strip()


def predict_emotion(text: str, model, tokenizer, label_encoder):
    cleaned_text = clean_text(text)
    sequence = tokenizer.texts_to_sequences([cleaned_text])
    padded_sequence = pad_sequences(sequence, maxlen=MAX_LENGTH)
    probabilities = model.predict(padded_sequence, verbose=0)[0]

    if probabilities.size != len(label_encoder.classes_):
        raise ValueError(
            "The model output does not match the saved label encoder."
        )

    predicted_index = int(np.argmax(probabilities))
    emotion = label_encoder.inverse_transform([predicted_index])[0]
    return emotion, float(probabilities[predicted_index]), probabilities


st.set_page_config(page_title="Emotion Classifier", page_icon="💬")
st.title("Emotion Classifier")
st.write(
    "Enter a sentence to classify its emotion with the saved 3-epoch LSTM model."
)

text = st.text_area(
    "Text to analyze",
    placeholder="For example: I feel excited about what comes next.",
    height=130,
)

if st.button("Analyze emotion", type="primary"):
    if not text.strip():
        st.warning("Enter some text before analyzing.")
    else:
        model, tokenizer, label_encoder = load_assets()
        emotion, confidence, probabilities = predict_emotion(
            text, model, tokenizer, label_encoder
        )

        st.subheader(f"Predicted emotion: {emotion}")
        st.metric("Confidence", f"{confidence:.1%}")

        scores = {
            str(label): float(probability)
            for label, probability in zip(
                label_encoder.classes_, probabilities
            )
        }
        st.caption("Model scores for each emotion")
        st.bar_chart(scores)

st.caption(
    "Model Disclaimer: This LSTM model provides experimental "
    "predictions across six emotion categories. Results may vary "
    "due to dataset limitations, class imbalance, and the subjective "
    "nature of human emotions. Predictions are indicative, not definitive."
)
