"""Aşama 4/5 - Sınıflandırma (LightGBM), anomali (Isolation Forest), öznitelik seçimi, açıklanabilirlik."""
from __future__ import annotations
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score,
                             average_precision_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from . import config as C


def lgbm(**kw):
    p = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
             random_state=C.SEED, n_jobs=2, verbose=-1)
    p.update(kw)
    return lgb.LGBMClassifier(**p)


def metrics(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return dict(f1=f1_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), accuracy=accuracy_score(y, pred),
                roc_auc=roc_auc_score(y, proba), pr_auc=average_precision_score(y, proba))


def cv_oof(X: pd.DataFrame, y: np.ndarray, model_fn=lgbm, n_splits=5, seed=C.SEED):
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        m = model_fn().fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    return oof


def select_features(X: pd.DataFrame, y: np.ndarray, keep_ratio=0.4, corr_thr=0.9, seed=C.SEED):
    """Yalnızca eğitim verisi üzerinde: (1) LightGBM gain önemi (5 tohum), (2) |r|>corr_thr olanlardan
    önemlisini tut, (3) ilk floor(keep_ratio * toplam) öznitelik. Böylece uzay >= %60 sadeleşir."""
    imp = np.zeros(X.shape[1])
    for s in range(5):
        m = lgbm(random_state=seed + s, importance_type="gain").fit(X, y)
        imp += m.feature_importances_ / max(m.feature_importances_.sum(), 1)
    imp = pd.Series(imp / 5, index=X.columns).sort_values(ascending=False)
    corr = X.corr(method="spearman").abs()
    kept = []
    for f in imp.index:
        if all(corr.loc[f, k] <= corr_thr for k in kept):
            kept.append(f)
    k = int(np.floor(keep_ratio * X.shape[1]))
    return kept[:k], imp


def isolation_forest_eval(X: pd.DataFrame, y: np.ndarray, prevalence=0.10, reps=20, seed=C.SEED):
    """Gerçekçi dengesizlikte (bot ~%10) denetimsiz anomali tespiti. Her tekrarda botlar alt-örneklenir."""
    rng = np.random.default_rng(seed)
    gi, bi = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    nb = int(round(len(gi) * prevalence / (1 - prevalence)))
    res = []
    for r in range(reps):
        idx = np.r_[gi, rng.choice(bi, nb, replace=False)]
        Z = StandardScaler().fit_transform(X.iloc[idx])
        iso = IsolationForest(n_estimators=300, contamination=prevalence, random_state=seed + r).fit(Z)
        score = -iso.score_samples(Z)
        pred = (iso.predict(Z) == -1).astype(int)
        yy = y[idx]
        res.append(dict(f1=f1_score(yy, pred), precision=precision_score(yy, pred, zero_division=0),
                        recall=recall_score(yy, pred), roc_auc=roc_auc_score(yy, score),
                        pr_auc=average_precision_score(yy, score)))
    return pd.DataFrame(res).agg(["mean", "std"]).to_dict()


def prevalence_eval(y, proba, prevalence=0.10, reps=200, seed=C.SEED, thr=0.5):
    """Test kümesinde botları alt-örnekleyerek %10 yaygınlıkta F1 / PR-AUC (ortalama)."""
    rng = np.random.default_rng(seed)
    gi, bi = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    nb = max(1, int(round(len(gi) * prevalence / (1 - prevalence))))
    out = []
    for _ in range(reps):
        idx = np.r_[gi, rng.choice(bi, min(nb, len(bi)), replace=False)]
        m = metrics(y[idx], proba[idx], thr)
        out.append(m)
    return pd.DataFrame(out).mean().to_dict()
