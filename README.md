# Phishing URL Detection

| File | Purpose |
|---|---|
| index.html, style.css, script.js | Web page |
| app.py | Connects the page to the ML model |
| train_model.py | Trains and saves the ensemble |
| url_features.py | Shared URL features |
| model_comparison.py | Compares all models (research results) |

## With the ML model (on your computer)
Keep the PhiUSIIL dataset zip or CSV in Downloads, then run:

    python -m pip install -r requirements.txt
    python train_model.py
    python app.py

Open http://127.0.0.1:5000

## On GitHub Pages
GitHub Pages cannot run Python, so the page uses hand-written rules there.

This is a student project. It can be wrong and is not a safety guarantee.
