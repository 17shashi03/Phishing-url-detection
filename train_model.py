"""Run once. Trains the ensemble and saves it to phishing_model.joblib."""
import warnings
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from url_features import clean, ensemble_scores, hand_features, matrix, split_url

warnings.filterwarnings("ignore", category=FutureWarning)


def group_split(hosts, seed):
    return next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(hosts, groups=hosts))


DOWNLOADS = Path.home() / "Downloads"
csv_file = DOWNLOADS / "PhiUSIIL_Phishing_URL_Dataset.csv"
if not csv_file.exists():
    with zipfile.ZipFile(DOWNLOADS / "phiusiil+phishing+url+dataset.zip") as z:
        z.extractall(DOWNLOADS)

df = pd.read_csv(csv_file, usecols=["URL", "label"], encoding="utf-8-sig").dropna()
df["URL"] = df["URL"].map(clean)
df = df.drop_duplicates("URL").reset_index(drop=True)
urls = df["URL"]
y = (df["label"] == 0).astype(int).to_numpy()  # 1 = phishing
hosts = urls.map(lambda u: split_url(u)[0]).to_numpy()

# Same split as the notebook
train_all, test = group_split(hosts, 42)
a, b = group_split(hosts[train_all], 7)
fit, val = train_all[a], train_all[b]

print("Preparing features ...")
hand = hand_features(urls.iloc[fit])
parts = {
    "url_vec": TfidfVectorizer(analyzer="char", ngram_range=(1, 5), max_features=100000, min_df=2, sublinear_tf=True),
    "host_vec": TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=50000, min_df=2, sublinear_tf=True),
    "word_vec": TfidfVectorizer(token_pattern=r"[A-Za-z0-9]+", max_features=30000, min_df=2, sublinear_tf=True),
    "scaler": StandardScaler().fit(hand),
}
parts["url_vec"].fit(urls.iloc[fit])
parts["host_vec"].fit(pd.Series(hosts[fit]))
parts["word_vec"].fit(urls.iloc[fit])
X = matrix(urls.iloc[fit], hand, parts)

print("Training Logistic Regression ...")
parts["logreg"] = LogisticRegression(C=10, max_iter=3000).fit(X, y[fit])
print("Training Linear SVM ...")
parts["svm"] = LinearSVC(C=0.5, max_iter=5000).fit(X, y[fit])
print("Training XGBoost ...")
parts["svd"] = TruncatedSVD(n_components=200, random_state=42).fit(X)
compact = np.hstack([parts["svd"].transform(X), parts["scaler"].transform(hand)]).astype(np.float32)
parts["xgb"] = XGBClassifier(n_estimators=500, max_depth=8, learning_rate=0.1, subsample=0.9,
                             colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=42).fit(compact, y[fit])

# Lower cut-off that catches about 91% of phishing URLs (used for the "suspicious" warning)
val_scores = ensemble_scores(urls.iloc[val], parts)
parts["low_cut"] = float(min(0.5, np.quantile(val_scores[y[val] == 1], 0.09, method="lower")))

pred = ensemble_scores(urls.iloc[test], parts) >= 0.5
print(f"Test accuracy {accuracy_score(y[test], pred):.4f}  precision {precision_score(y[test], pred, zero_division=0):.4f}"
      f"  recall {recall_score(y[test], pred):.4f}")

joblib.dump(parts, Path(__file__).parent / "phishing_model.joblib")
print("Saved phishing_model.joblib")
