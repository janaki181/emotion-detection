# Emotion Classifier

A Streamlit app for classifying a sentence into one of six emotion categories
with the project's saved LSTM model. The app reproduces the notebook's text
cleaning and tokenization steps, then displays the predicted category, its
confidence score, and the scores for all categories.

## Live demo

Try the deployed app: [(https://emotion-detection-4y8g.onrender.com/)]

## What the app does

1. Accepts a sentence in the Streamlit text box.
2. Cleans the text using the same rules as the notebook.
3. Converts the cleaned sentence to token IDs with the saved Keras tokenizer.
4. Pads or truncates the sequence to the model's expected length of 66 tokens.
5. Runs inference with `lstm_model_3_epoch.keras`.
6. Uses `label_encoder.pkl` to map the highest-scoring output back to an
   emotion name.
7. Shows the predicted emotion, its softmax score as a percentage, and a chart
   of scores for all six emotions.

The app loads the saved model and preprocessing assets once per Streamlit
process. It performs inference only; it does not train or update the model.
Submitting blank input shows a prompt instead of running a prediction.

## Text preprocessing

The preprocessing in `app.py` follows the cleaning step in `NLP.ipynb`:

- Convert text to lowercase.
- Remove the emoji ranges handled by the notebook's emoji regular expression.
- Replace characters other than lowercase ASCII letters, digits, and spaces
  with the Unicode replacement character (`�`).
- Collapse repeated whitespace and trim leading/trailing whitespace.

The saved tokenizer converts words to integer IDs. The model expects sequences
of 66 tokens. As in Keras `pad_sequences` defaults used by the notebook, short
sequences are padded at the beginning and long sequences are truncated from
the beginning. Words not present in the saved tokenizer vocabulary do not
produce token IDs.

## Model and output

The app uses the saved `lstm_model_3_epoch.keras` artifact. Its input shape is
`(batch, 66)` and it produces six softmax outputs. The notebook's LSTM
architecture uses:

- An embedding layer with 128-dimensional word vectors.
- An LSTM layer with 128 units and 0.3 input and recurrent dropout.
- A 64-unit ReLU dense layer followed by 0.3 dropout.
- A six-unit softmax output layer.

The six labels in the saved encoder are `anger`, `fear`, `joy`, `love`,
`sadness`, and `surprise`. The displayed confidence is the model's highest
softmax output, not a calibrated measure of certainty. All category scores are
shown so the prediction can be interpreted in context.

In the notebook, `train.txt` is read as semicolon-separated text and emotion
labels are label-encoded and one-hot encoded. The LSTM training cell uses an
80/20 train/holdout split with `random_state=42`, Adam, categorical
cross-entropy, a batch size of 32, and five epochs. The app loads the file
named `lstm_model_3_epoch.keras` and does not infer or change its training
history. Verify the model artifact's provenance separately if its exact
training epoch count matters.

## Project files

```text
NLP/
├── app.py                       # Streamlit UI and inference pipeline
├── NLP.ipynb                    # Data preparation, experiments, and model code
├── lstm_model_3_epoch.keras     # LSTM model used by the app
├── tokenizer.pkl                # Fitted text tokenizer
├── label_encoder.pkl            # Emotion label mapping
├── train.txt                    # Text/emotion training data
├── val.txt                      # Validation data
├── test.txt                     # Test data
├── cleaned_data.xlsx            # Cleaned data exported by the notebook
├── emotion_model (1).h5         # Additional model artifact; not used by app.py
├── requirements.txt             # Python dependencies
└── README.md
```

Keep the model, tokenizer, and label encoder beside `app.py`. The app resolves
their locations relative to its own file, so it can also be started from a
different current working directory.

## Run locally

Python 3.12 is recommended. From this project directory, create and activate a
virtual environment, then install the dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start the app:

```powershell
streamlit run app.py
```

By default, Streamlit serves the app at `http://localhost:8501`. For a
deployment platform that supplies a `PORT` environment variable, use:

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port $PORT
```

## Dependencies

- Streamlit provides the web interface.
- TensorFlow loads the Keras model and applies the saved tokenizer's sequence
  padding.
- scikit-learn provides the `LabelEncoder` class used by the saved label
  encoder. Version 1.6.1 matches the version that created the pickle.

## Limitations

This is an experimental text classifier. Results can vary due to dataset
limitations, class imbalance, ambiguous language, and the subjective nature
of emotions. Predictions are indicative, not definitive. A high softmax score
does not guarantee that the prediction is correct.
