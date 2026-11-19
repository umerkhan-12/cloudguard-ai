"""TF-IDF + one-vs-rest logistic regression for multi-label text classification.

Saved as plain ``.npz`` + ``.json`` (vocabulary, idf, weights) rather than a
pickle, so a model trained on Colab loads on any machine regardless of the
installed scikit-learn version.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# identifiers, service:Action pairs (incl. wildcards), bare '*', CIDR blocks
TOKEN_PATTERN = r"\d+\.\d+\.\d+\.\d+/\d+|[A-Za-z_][A-Za-z0-9_]*(?::[A-Za-z0-9_]*\*?)?|\*"


class LinearTextModel:
    def __init__(self, labels: list[str], max_features: int = 50_000, min_df: int = 2,
                 ngram_range=(1, 2), C: float = 4.0):
        self.labels = list(labels)
        self.params = {"max_features": max_features, "min_df": min_df,
                       "ngram_range": list(ngram_range), "C": C}
        self.vec: TfidfVectorizer | None = None
        self.coef: np.ndarray | None = None        # [L, V]
        self.intercept: np.ndarray | None = None   # [L]
        self.thresholds = np.full(len(self.labels), 0.5)

    def _vectorizer(self, vocabulary=None) -> TfidfVectorizer:
        p = self.params
        return TfidfVectorizer(token_pattern=TOKEN_PATTERN, lowercase=True, sublinear_tf=True,
                               ngram_range=tuple(p["ngram_range"]), vocabulary=vocabulary,
                               max_features=None if vocabulary else p["max_features"],
                               min_df=1 if vocabulary else p["min_df"], dtype=np.float32)

    def fit(self, texts: list[str], Y: np.ndarray, verbose: bool = False) -> "LinearTextModel":
        self.vec = self._vectorizer()
        X = self.vec.fit_transform(texts)
        L, V = Y.shape[1], X.shape[1]
        self.coef = np.zeros((L, V), dtype=np.float32)
        self.intercept = np.full(L, -10.0, dtype=np.float32)
        for j in range(L):
            y = Y[:, j]
            if y.sum() == 0 or y.sum() == len(y):
                continue
            lr = LogisticRegression(C=self.params["C"], solver="liblinear",
                                    class_weight="balanced", max_iter=300)
            lr.fit(X, y)
            self.coef[j] = lr.coef_[0]
            self.intercept[j] = lr.intercept_[0]
            if verbose:
                print(f"    fitted {self.labels[j]} ({int(y.sum())} positives)")
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        X = self.vec.transform(texts)
        z = X @ self.coef.T + self.intercept
        return 1.0 / (1.0 + np.exp(-np.asarray(z)))

    def predict(self, texts: list[str]) -> np.ndarray:
        return (self.predict_proba(texts) >= self.thresholds).astype(int)

    def explain(self, text: str, label: str, k: int = 8) -> list[tuple[str, float]]:
        """Tokens of ``text`` that push the prediction for ``label`` the most."""
        j = self.labels.index(label)
        x = self.vec.transform([text])
        contrib = x.multiply(self.coef[j]).tocoo()
        names = self.vec.get_feature_names_out()
        pairs = sorted(zip(contrib.col, contrib.data), key=lambda t: -abs(t[1]))[:k]
        return [(str(names[c]), float(v)) for c, v in pairs]

    # -- persistence ---------------------------------------------------------
    def save(self, folder: Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        vocab = sorted(self.vec.vocabulary_, key=self.vec.vocabulary_.get)
        np.savez_compressed(folder / "weights.npz", coef=self.coef, intercept=self.intercept,
                            idf=self.vec.idf_.astype(np.float32), thresholds=self.thresholds)
        (folder / "model.json").write_text(json.dumps(
            {"labels": self.labels, "params": self.params, "vocabulary": vocab}))

    @classmethod
    def load(cls, folder: Path) -> "LinearTextModel":
        folder = Path(folder)
        meta = json.loads((folder / "model.json").read_text())
        w = np.load(folder / "weights.npz")
        p = meta["params"]
        m = cls(meta["labels"], p["max_features"], p["min_df"], tuple(p["ngram_range"]), p["C"])
        m.vec = m._vectorizer({t: i for i, t in enumerate(meta["vocabulary"])})
        m.vec.idf_ = w["idf"].astype(np.float64)
        m.coef, m.intercept, m.thresholds = w["coef"], w["intercept"], w["thresholds"]
        return m
