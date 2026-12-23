"""Pabrik model. Konfigurasi LR, DT, RF, dan HGB sama dengan Milestone 1."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .data_preprocessing import RANDOM_STATE, buat_preprocessor

NAMA_MODEL = {"LR": "Logistic Regression", "DT": "Decision Tree", "RF": "Random Forest", "HGB": "Hist. Gradient Boosting",
              "ET": "Extra Trees", "XGB": "XGBoost", "LGBM": "LightGBM", "GNB": "Gaussian Naive Bayes", "Dummy": "Dummy (prior)"}
IMBALANCE_M1 = {"LR": "balanced", "DT": "balanced", "RF": None, "HGB": None}     # hasil E2 Milestone 1


def buat_estimator(model, class_weight=None, **ubah):
    if model == "LR":
        dasar = LogisticRegression(class_weight=class_weight, max_iter=1000, random_state=RANDOM_STATE)
    elif model == "DT":
        dasar = DecisionTreeClassifier(class_weight=class_weight, max_depth=12, min_samples_leaf=20, random_state=RANDOM_STATE)
    elif model == "RF":
        dasar = RandomForestClassifier(n_estimators=100, class_weight=class_weight, max_depth=12, min_samples_leaf=5,
                                       max_samples=0.1, n_jobs=-1, random_state=RANDOM_STATE)
    elif model == "HGB":
        dasar = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, l2_regularization=10.0, class_weight=class_weight,
                                               early_stopping=False, random_state=RANDOM_STATE)
    elif model == "ET":
        dasar = ExtraTreesClassifier(n_estimators=100, class_weight=class_weight, max_depth=12, min_samples_leaf=5, bootstrap=True,
                                     max_samples=0.1, n_jobs=-1, random_state=RANDOM_STATE)
    elif model == "XGB":
        from xgboost import XGBClassifier
        dasar = XGBClassifier(n_estimators=200, learning_rate=0.1, max_leaves=31, max_depth=0, grow_policy="lossguide", tree_method="hist",
                              reg_lambda=10.0, eval_metric="aucpr", n_jobs=-1, random_state=RANDOM_STATE)
    elif model == "LGBM":
        from lightgbm import LGBMClassifier
        dasar = LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, min_child_samples=20, reg_lambda=10.0,
                               class_weight=class_weight, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
    elif model == "GNB":
        dasar = GaussianNB()
    elif model == "Dummy":
        dasar = DummyClassifier(strategy="prior")
    else:
        raise ValueError(model)
    return dasar.set_params(**ubah) if ubah else dasar


def buat_pipeline(model, fitur, class_weight=None, **ubah):
    return Pipeline([("pre", buat_preprocessor(fitur)), ("model", buat_estimator(model, class_weight, **ubah))])


class SkorAnomali(BaseEstimator, ClassifierMixin):
    """Isolation Forest murni: label hanya dipakai untuk melatih pada transaksi normal."""

    def __init__(self, fitur=None, n_estimators=200, max_samples=4096):
        self.fitur, self.n_estimators, self.max_samples = fitur, n_estimators, max_samples

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.pre_ = buat_preprocessor(self.fitur)
        Z = self.pre_.fit_transform(X[self.fitur])
        self.iso_ = IsolationForest(n_estimators=self.n_estimators, max_samples=self.max_samples, n_jobs=-1,
                                    random_state=RANDOM_STATE).fit(Z[y == 0])
        return self

    def skor(self, X):
        return -self.iso_.score_samples(self.pre_.transform(X[self.fitur]))

    def predict_proba(self, X):
        s = self.skor(X)
        return np.column_stack([1 - s, s])


class HibridaAnomali(BaseEstimator, ClassifierMixin):
    """Skor Isolation Forest ditambahkan sebagai fitur untuk model terawasi."""

    def __init__(self, fitur=None, model="HGB"):
        self.fitur, self.model = fitur, model

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.anomali_ = SkorAnomali(self.fitur).fit(X, y)
        F = X[self.fitur].assign(skor_anomali=self.anomali_.skor(X))
        self.pipa_ = buat_pipeline(self.model, self.fitur + ["skor_anomali"]).fit(F, y)
        return self

    def predict_proba(self, X):
        return self.pipa_.predict_proba(X[self.fitur].assign(skor_anomali=self.anomali_.skor(X)))


class BaggingSeimbang(BaseEstimator, ClassifierMixin):
    """Beberapa model, masing-masing dilatih pada semua fraud dan sampel normal berbeda (undersampling di data latih saja)."""

    def __init__(self, fitur=None, model="HGB", n_model=10, rasio=50):
        self.fitur, self.model, self.n_model, self.rasio = fitur, model, n_model, rasio

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array([0, 1])
        rng = np.random.default_rng(RANDOM_STATE)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        self.model_ = []
        for i in range(self.n_model):
            idx = np.concatenate([pos, rng.choice(neg, min(self.rasio * len(pos), len(neg)), replace=False)])
            self.model_.append(buat_pipeline(self.model, self.fitur, random_state=RANDOM_STATE + i).fit(X.iloc[idx][self.fitur], y[idx]))
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X[self.fitur]) for m in self.model_], axis=0)


class RataRataModel(BaseEstimator, ClassifierMixin):
    """Soft voting pada skala logit dari beberapa pipeline."""

    def __init__(self, anggota=None):
        self.anggota = anggota

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.model_ = [clone(m).fit(X, y) for m in self.anggota]
        return self

    def predict_proba(self, X):
        p = np.clip([m.predict_proba(X)[:, 1] for m in self.model_], 1e-7, 1 - 1e-7)
        z = np.log(p / (1 - p)).mean(axis=0)
        s = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - s, s])
