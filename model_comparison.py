import math, re, time, warnings, zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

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


warnings.filterwarnings("ignore", category=FutureWarning)
TARGET_RECALL = 0.91  # a little above 0.90, so the test set is likely to reach 0.90


def group_split(hosts, size, seed):
    return next(GroupShuffleSplit(n_splits=1, test_size=size, random_state=seed).split(hosts, groups=hosts))


def get_scores(model, X):
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)


def main(csv_path):
    df = pd.read_csv(csv_path, usecols=["URL", "label"], encoding="utf-8-sig").dropna()
    df["URL"] = df["URL"].map(clean)
    df = df.drop_duplicates("URL").reset_index(drop=True)
    urls = df["URL"]
    y = (df["label"] == 0).astype(int).to_numpy()  # 1 = phishing
    hosts = urls.map(lambda u: split_url(u)[0]).to_numpy()
    hand = pd.DataFrame([features(u) for u in urls])

    # Three parts with no shared hosts: fit (train), val (choose threshold), test (final result)
    train_all, test = group_split(hosts, 0.2, 42)
    a, b = group_split(hosts[train_all], 0.2, 7)
    fit, val = train_all[a], train_all[b]

    # Text patterns, learned from the training part only:
    # whole URL characters, website-name characters, and words between symbols
    host_text = pd.Series(hosts)
    url_vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), max_features=100000, min_df=2, sublinear_tf=True)
    host_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=50000, min_df=2, sublinear_tf=True)
    word_vec = TfidfVectorizer(token_pattern=r"[A-Za-z0-9]+", max_features=30000, min_df=2, sublinear_tf=True)
    url_vec.fit(urls.iloc[fit])
    host_vec.fit(host_text.iloc[fit])
    word_vec.fit(urls.iloc[fit])
    scaler = StandardScaler().fit(hand.iloc[fit])

    def matrix(idx):
        return hstack([url_vec.transform(urls.iloc[idx]), host_vec.transform(host_text.iloc[idx]),
                       word_vec.transform(urls.iloc[idx]), csr_matrix(scaler.transform(hand.iloc[idx]))]).tocsr()

    print("Preparing features ...")
    Xfit, Xval, Xte = matrix(fit), matrix(val), matrix(test)
    yfit, yval, yte = y[fit], y[val], y[test]

    # Random Forest and XGBoost use a compact version (200 components), which is much faster
    svd = TruncatedSVD(n_components=200, random_state=42).fit(Xfit)

    def compact(X, idx):
        return np.hstack([svd.transform(X), scaler.transform(hand.iloc[idx])]).astype(np.float32)

    Cfit, Cval, Cte = compact(Xfit, fit), compact(Xval, val), compact(Xte, test)

    models = {
        "Logistic Regression": (LogisticRegression(C=10, max_iter=3000), Xfit, Xval, Xte),
        "Linear SVM": (LinearSVC(C=0.5, max_iter=5000), Xfit, Xval, Xte),
        "Random Forest": (RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=42),
                          Cfit, Cval, Cte),
        "XGBoost": (XGBClassifier(n_estimators=500, max_depth=8, learning_rate=0.1, subsample=0.9,
                                  colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=42),
                    Cfit, Cval, Cte),
    }
    rows, probs = [], {}

    def evaluate(name, val_scores, test_scores, default_cut, ms):
        # Both cut-offs are chosen on the validation part, never on the test part
        cuts = np.quantile(val_scores, np.linspace(0.05, 0.95, 181))
        best_cut = max(cuts, key=lambda c: accuracy_score(yval, val_scores >= c))
        recall_cut = min(default_cut, np.quantile(val_scores[yval == 1], 1 - TARGET_RECALL, method="lower"))
        for setting, cut in [("default", default_cut), ("best accuracy", best_cut), ("high recall", recall_cut)]:
            pred = (test_scores >= cut).astype(int)
            rows.append([name, setting, accuracy_score(yte, pred), precision_score(yte, pred, zero_division=0),
                         recall_score(yte, pred), f1_score(yte, pred), ms])
            print(f"{name} | {setting}: accuracy {rows[-1][2]:.4f}  precision {rows[-1][3]:.4f}  "
                  f"recall {rows[-1][4]:.4f}  F1 {rows[-1][5]:.4f}")
        columns = ["Model", "Setting", "Accuracy", "Precision", "Recall", "F1", "Model ms per URL"]
        pd.DataFrame(rows, columns=columns).to_csv("results_improved.csv", index=False)  # saved after every model

    for name, (model, A, B, C) in models.items():
        print("Training", name, "...")
        model.fit(A, yfit)
        val_scores = get_scores(model, B)
        start = time.perf_counter()
        test_scores = get_scores(model, C)
        ms = (time.perf_counter() - start) / len(yte) * 1000
        is_prob = hasattr(model, "predict_proba")
        evaluate(name, val_scores, test_scores, 0.5 if is_prob else 0.0, ms)
        to_prob = (lambda s: s) if is_prob else (lambda s: 1 / (1 + np.exp(-2 * s)))
        probs[name] = (to_prob(val_scores), to_prob(test_scores), ms)

    # Ensemble: average of the three strongest kinds of model
    members = ["Logistic Regression", "Linear SVM", "XGBoost"]
    evaluate("Ensemble", sum(probs[m][0] for m in members) / 3, sum(probs[m][1] for m in members) / 3,
             0.5, sum(probs[m][2] for m in members))

    res = pd.DataFrame(rows, columns=["Model", "Setting", "Accuracy", "Precision", "Recall", "F1", "Model ms per URL"])
    print()
    print(res.round(4).to_string(index=False))

    for setting, file in [("default", "comparison_default.png"), ("best accuracy", "comparison_best_accuracy.png"), ("high recall", "comparison_high_recall.png")]:
        part = res[res["Setting"] == setting].set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]]
        part.plot.bar(rot=15, figsize=(9, 5), ylim=(0, 1), title=setting.title() + " setting")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(file, dpi=200)
        plt.show()


folder = Path.home() / "Downloads"
csv_file = folder / "PhiUSIIL_Phishing_URL_Dataset.csv"
if not csv_file.exists():
    with zipfile.ZipFile(folder / "phiusiil+phishing+url+dataset.zip") as z:
        z.extractall(folder)
main(csv_file)
