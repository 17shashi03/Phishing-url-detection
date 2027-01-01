"""URL cleaning, features and ensemble scoring, shared by training and the web app."""
import math
import re
from collections import Counter
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

WORDS = ["login", "verify", "secure", "account", "update", "bank", "confirm", "signin", "password", "free"]
IP = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def clean(url):
    """Drop scheme and 'www.' so the models cannot rely on how the dataset wrote its URLs."""
    url = re.sub(r"^[a-z]+://", "", str(url).strip(), flags=re.I)
    return re.sub(r"^www\.", "", url, flags=re.I).rstrip("/")


def split_url(url):
    try:
        p = urlsplit("http://" + url)
        return (p.hostname or ""), p.path, p.query
    except ValueError:  # badly formed URL
        return url.split("/")[0].lower(), "", ""


def entropy(s):
    return -sum(c / len(s) * math.log2(c / len(s)) for c in Counter(s).values()) if s else 0.0


def features(url):
    host, path, query = split_url(url)
    n = max(len(url), 1)
    return {
        "url_length": len(url),
        "host_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "dots": url.count("."),
        "hyphens": url.count("-"),
        "underscores": url.count("_"),
        "slashes": url.count("/"),
        "at_symbols": url.count("@"),
        "question_marks": url.count("?"),
        "equals": url.count("="),
        "percent": url.count("%"),
        "digit_ratio": sum(c.isdigit() for c in url) / n,
        "letter_ratio": sum(c.isalpha() for c in url) / n,
        "host_digits": sum(c.isdigit() for c in host),
        "subdomains": 0 if IP.match(host) else max(host.count(".") - 1, 0),
        "is_ip": int(bool(IP.match(host))),
        "suspicious_words": sum(w in url.lower() for w in WORDS),
        "host_entropy": entropy(host),
    }


def hand_features(urls):
    return pd.DataFrame([features(u) for u in urls])


def matrix(urls, hand, parts):
    """Text patterns plus the scaled URL features."""
    text = pd.Series(list(urls))
    hosts = text.map(lambda u: split_url(u)[0])
    return hstack([parts["url_vec"].transform(text), parts["host_vec"].transform(hosts),
                   parts["word_vec"].transform(text), csr_matrix(parts["scaler"].transform(hand))]).tocsr()


def ensemble_scores(urls, parts):
    """Average of Logistic Regression, Linear SVM and XGBoost, as in the notebook."""
    hand = hand_features(urls)
    X = matrix(urls, hand, parts)
    compact = np.hstack([parts["svd"].transform(X), parts["scaler"].transform(hand)]).astype(np.float32)
    lr = parts["logreg"].predict_proba(X)[:, 1]
    svm = 1 / (1 + np.exp(-2 * parts["svm"].decision_function(X)))
    xgb = parts["xgb"].predict_proba(compact)[:, 1]
    return (lr + svm + xgb) / 3
