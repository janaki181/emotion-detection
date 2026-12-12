# Emotion Classifier

The Streamlit app uses the saved 3-epoch LSTM model, tokenizer, and label
encoder to predict an emotion and show its confidence scores.

## Run locally

Create and activate a Python 3.12 virtual environment, then install the
dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start the app from this folder:

```powershell
streamlit run app.py
```
