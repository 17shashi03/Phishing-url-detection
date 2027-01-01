"""Serves the web page and answers /check with the ML model. The pasted link is never opened."""
from pathlib import Path

import joblib
from flask import Flask, abort, jsonify, request, send_from_directory

from url_features import clean, ensemble_scores

FOLDER = Path(__file__).parent
MODEL_FILE = FOLDER / "phishing_model.joblib"
if not MODEL_FILE.exists():
    raise SystemExit("Model not found. Run: python train_model.py")

saved = joblib.load(MODEL_FILE)
app = Flask(__name__, static_folder=None)


@app.route("/")
def home():
    return send_from_directory(FOLDER, "index.html")


@app.route("/<name>")
def web_file(name):
    if name not in {"index.html", "style.css", "script.js"}:
        abort(404)
    return send_from_directory(FOLDER, name)


@app.post("/check")
def check():
    data = request.get_json(silent=True) or {}
    url = clean(data.get("url", ""))
    if not url or " " in url or "." not in url or len(url) > 2000:
        return jsonify(error="Please paste a valid link."), 400
    score = float(ensemble_scores([url], saved)[0])
    result = "phishing" if score >= 0.5 else "suspicious" if score >= saved["low_cut"] else "genuine"
    return jsonify(result=result, score=round(score * 100))


if __name__ == "__main__":
    app.run(port=5000)
