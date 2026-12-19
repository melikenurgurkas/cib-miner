"""Aşama 3 - Öznitelik mühendisliği: topolojik + zamansal + içerik (+ baz çizgi için profil)."""
from __future__ import annotations
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from . import config as C

TOPO = ["degree", "strength", "degree_centrality", "pagerank", "betweenness", "clustering",
        "coreness", "mean_edge_w", "max_edge_w", "comm_size_log", "comm_density", "comm_mean_w",
        "comm_strength_share"]
TEMP = ["log_n_tweets", "tweets_per_active_day", "log_ia_mean", "log_ia_var", "ia_cv", "burstiness",
        "log_ia_median", "frac_gap_le_30s", "frac_gap_le_5s", "hour_entropy", "weekday_entropy",
        "ia_entropy", "sync_ratio"]
CONT = ["rt_ratio", "hashtag_rate", "mention_rate", "dup_text_ratio", "tfidf_overlap"]
PROF = ["p_statuses", "p_followers", "p_friends", "p_favourites", "p_listed", "p_ff_ratio",
        "p_default_profile", "p_geo", "p_verified", "p_desc_len", "p_name_len", "p_digit_ratio"]
GROUPS = {"topolojik": TOPO, "zamansal": TEMP, "içerik": CONT}
CIB = TOPO + TEMP + CONT


def _entropy(counts):
    p = counts / max(counts.sum(), 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def temporal_features(df: pd.DataFrame, users: np.ndarray, sync_events: np.ndarray) -> pd.DataFrame:
    rows = {}
    d = df.sort_values(["user_id", "ts"])
    for uid, ts in d.groupby("user_id")["ts"]:
        t = ts.values.astype("int64")
        n = len(t)
        gaps = np.diff(t).astype("float64") if n > 1 else np.array([0.0])
        mu, sd = gaps.mean(), gaps.std()
        days = np.unique(t // 86400)
        hist, _ = np.histogram(np.log2(gaps + 1), bins=np.arange(0, 28, 1.0))
        rows[uid] = dict(
            n=n, log_n_tweets=np.log1p(n), tweets_per_active_day=n / max(len(days), 1),
            log_ia_mean=np.log1p(mu), log_ia_var=np.log1p(gaps.var()),
            ia_cv=sd / mu if mu > 0 else 0.0,
            burstiness=(sd - mu) / (sd + mu) if (sd + mu) > 0 else 0.0,   # Goh & Barabasi B
            log_ia_median=np.log1p(np.median(gaps)),
            frac_gap_le_30s=float((gaps <= 30).mean()), frac_gap_le_5s=float((gaps <= 5).mean()),
            hour_entropy=_entropy(np.bincount((t % 86400) // 3600, minlength=24).astype(float)),
            weekday_entropy=_entropy(np.bincount(((t // 86400) + 4) % 7, minlength=7).astype(float)),
            ia_entropy=_entropy(hist.astype(float)))
    out = pd.DataFrame.from_dict(rows, orient="index").reindex(users)
    out["sync_ratio"] = sync_events / (out["n"].values * 1.0)
    return out.drop(columns="n")


def content_features(df: pd.DataFrame, users: np.ndarray, sample=40, seed=C.SEED, max_features=20000) -> pd.DataFrame:
    d = df.assign(_h=(df.hashtags != "").astype("float32"), _m=(df.mentions != "").astype("float32"),
                  _rt=df.is_rt.astype("float32"))
    g = d.groupby("user_id")
    base = pd.DataFrame({"rt_ratio": g["_rt"].mean(), "hashtag_rate": g["_h"].mean(),
                         "mention_rate": g["_m"].mean(),
                         "dup_text_ratio": 1 - g["txt_hash"].nunique() / g.size()}).reindex(users)
    # TF-IDF kosinüs örtüşmesi: kullanıcı başına <= `sample` tweet
    samp = (df[["user_id", "clean_text"]].sample(frac=1.0, random_state=seed)
            .groupby("user_id", sort=True).head(sample).sort_values("user_id", kind="stable"))
    samp = samp[samp.clean_text.str.len() > 3]
    X = TfidfVectorizer(max_features=max_features, min_df=3, sublinear_tf=True).fit_transform(samp.clean_text)
    uid = samp.user_id.values
    overlap = {}
    bounds = np.flatnonzero(np.r_[True, uid[1:] != uid[:-1], True])
    for s, e in zip(bounds[:-1], bounds[1:]):
        m = e - s
        if m < 2:
            overlap[uid[s]] = 0.0; continue
        B = X[s:e]
        S = (B @ B.T).toarray()
        overlap[uid[s]] = float((S.sum() - np.trace(S)) / (m * (m - 1)))
    base["tfidf_overlap"] = pd.Series(overlap).reindex(users).fillna(0.0).values
    return base


def profile_features(users_df: pd.DataFrame, users: np.ndarray) -> pd.DataFrame:
    u = users_df.drop_duplicates("id").set_index("id").reindex(users)
    num = lambda c: pd.to_numeric(u[c], errors="coerce")
    out = pd.DataFrame(index=range(len(users)))
    out["p_statuses"] = np.log1p(num("statuses_count").values)
    out["p_followers"] = np.log1p(num("followers_count").values)
    out["p_friends"] = np.log1p(num("friends_count").values)
    out["p_favourites"] = np.log1p(num("favourites_count").values)
    out["p_listed"] = np.log1p(num("listed_count").values)
    out["p_ff_ratio"] = np.log1p(num("followers_count").values) - np.log1p(num("friends_count").values)
    out["p_default_profile"] = num("default_profile").fillna(0).values
    out["p_geo"] = num("geo_enabled").fillna(0).values
    out["p_verified"] = num("verified").fillna(0).values
    out["p_desc_len"] = u["description"].fillna("").astype(str).str.len().values
    out["p_name_len"] = u["screen_name"].fillna("").astype(str).str.len().values
    out["p_digit_ratio"] = u["screen_name"].fillna("").astype(str).map(
        lambda s: sum(c.isdigit() for c in s) / max(len(s), 1)).values
    return out


def topological_features(g, comm_labels: np.ndarray, betweenness_cutoff=None) -> pd.DataFrame:
    n = g.vcount()
    w = g.es["weight"] if g.ecount() else None
    deg = np.array(g.degree(), dtype=float)
    strength = np.array(g.strength(weights="weight"), dtype=float) if w else np.zeros(n)
    inv = [1.0 / max(x, 1e-6) for x in w] if w else None
    f = pd.DataFrame({
        "degree": deg, "strength": strength, "degree_centrality": deg / max(n - 1, 1),
        "pagerank": g.pagerank(weights="weight") if w else np.zeros(n),
        "betweenness": np.array(g.betweenness(weights=inv, cutoff=betweenness_cutoff)) / max((n - 1) * (n - 2) / 2, 1) if w else np.zeros(n),
        "clustering": np.nan_to_num(g.transitivity_local_undirected(mode="zero", weights="weight") if w else np.zeros(n)),
        "coreness": np.array(g.coreness(), dtype=float)})
    f["mean_edge_w"] = np.where(deg > 0, strength / np.maximum(deg, 1), 0.0)
    mx = np.zeros(n)
    for e, ww in zip(g.get_edgelist(), w or []):
        mx[e[0]] = max(mx[e[0]], ww); mx[e[1]] = max(mx[e[1]], ww)
    f["max_edge_w"] = mx
    # topluluk düzeyi (aynı kümedeki komşular)
    c = comm_labels
    size = pd.Series(c).map(pd.Series(c).value_counts()).values.astype(float)
    es = g.get_edgelist()
    intra = np.zeros(n); intra_w = np.zeros(n)
    for (a, b), ww in zip(es, w or []):
        if c[a] == c[b]:
            intra[a] += 1; intra[b] += 1; intra_w[a] += ww; intra_w[b] += ww
    comm_edges = pd.Series(intra).groupby(c).transform("sum").values / 2
    comm_wsum = pd.Series(intra_w).groupby(c).transform("sum").values / 2
    f["comm_size_log"] = np.log1p(size)
    f["comm_density"] = np.where(size > 1, comm_edges / np.maximum(size * (size - 1) / 2, 1), 0.0)
    f["comm_mean_w"] = np.where(comm_edges > 0, comm_wsum / np.maximum(comm_edges, 1), 0.0)
    f["comm_strength_share"] = np.where(strength > 0, intra_w / np.maximum(strength, 1e-9), 0.0)
    return f
