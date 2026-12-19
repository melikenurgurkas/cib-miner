"""Aşama 2 - Koordinasyon grafı inşası.

Kullanıcılar düğüm; aynı içeriği (retweet edilen tweet, aynı normalize metin,
aynı hashtag) kısa bir zaman penceresi içinde paylaşmaları kenar kanıtıdır.

    W_ij = ALPHA * Jaccard(H_i, H_j) + BETA * exp(-LAMBDA * dt_ij)

H_u   : kullanıcının paylaştığı içerik öğeleri kümesi (rt kaynağı, metin özeti, hashtag)
dt_ij : i ve j'nin ortak öğe üzerindeki eşzamanlı eylemleri arasındaki ortalama zaman farkı (sn)

Tüm adımlar vektörleştirilmiştir (O(n^2) kullanıcı çifti taraması yapılmaz): yalnızca
aynı öğeyi pencere içinde paylaşan çiftler üretilir.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import scipy.sparse as sp
from . import config as C

ITEM_RT, ITEM_TX, ITEM_HT = 0, 1, 2


def build_events(df: pd.DataFrame):
    """Tweet tablosundan (user, ts, item, type) olay tablosu üretir. Kullanıcıları 0..n-1'e eşler."""
    users, uidx = np.unique(df["user_id"].values, return_inverse=True)
    d = df.assign(u=uidx)
    parts = []
    rt = d[d.rt_src > 0]
    parts.append(pd.DataFrame({"u": rt.u.values, "ts": rt.ts.values,
                               "item": rt.rt_src.values * 4 + ITEM_RT, "typ": ITEM_RT}))
    tx = d[d.txt_hash > 0]
    parts.append(pd.DataFrame({"u": tx.u.values, "ts": tx.ts.values,
                               "item": tx.txt_hash.values * 4 + ITEM_TX, "typ": ITEM_TX}))
    ht = d[d.hashtags != ""][["u", "ts", "hashtags"]]
    if len(ht):
        ht = ht.assign(h=ht.hashtags.str.split(" ")).explode("h")
        codes, _ = pd.factorize(ht.h)
        parts.append(pd.DataFrame({"u": ht.u.values, "ts": ht.ts.values,
                                   "item": codes.astype("int64") * 4 + ITEM_HT, "typ": ITEM_HT}))
    ev = pd.concat(parts, ignore_index=True).drop_duplicates(["u", "item", "ts"])
    ev = ev.sort_values(["item", "ts"], kind="stable").reset_index(drop=True)
    return users, ev


def mine_pairs(ev: pd.DataFrame, n_users: int, window=C.SYNC_WINDOW, k=C.PAIR_NEIGHBORS):
    """Aynı öğe üzerinde <= window sn içinde farklı kullanıcı çiftlerini bulur."""
    item, ts, u, typ = (ev[c].values for c in ("item", "ts", "u", "typ"))
    a_l, b_l, dt_l, t_l = [], [], [], []
    flagged = np.zeros(len(ev), dtype=bool)
    for s in range(1, k + 1):
        m = (item[:-s] == item[s:]) & (u[:-s] != u[s:]) & ((ts[s:] - ts[:-s]) <= window)
        if not m.any():
            continue
        i = np.nonzero(m)[0]
        flagged[i] = True; flagged[i + s] = True
        a, b = u[i], u[i + s]
        a_l.append(np.minimum(a, b)); b_l.append(np.maximum(a, b))
        dt_l.append((ts[i + s] - ts[i]).astype("float64")); t_l.append(typ[i])
    if not a_l:
        return pd.DataFrame(columns=["a", "b", "n", "dt", "n_rt", "n_tx", "n_ht"]), np.zeros(n_users)
    P = pd.DataFrame({"a": np.concatenate(a_l), "b": np.concatenate(b_l),
                      "dt": np.concatenate(dt_l), "typ": np.concatenate(t_l)})
    P["key"] = P.a.astype("int64") * n_users + P.b
    g = P.groupby("key").agg(n=("dt", "size"), dt=("dt", "mean"),
                             n_rt=("typ", lambda s: (s == ITEM_RT).sum()),
                             n_tx=("typ", lambda s: (s == ITEM_TX).sum()),
                             n_ht=("typ", lambda s: (s == ITEM_HT).sum())).reset_index()
    g["a"] = g.key // n_users; g["b"] = g.key % n_users
    sync_events = np.bincount(u[flagged], minlength=n_users).astype("float64")
    return g.drop(columns="key"), sync_events


def item_matrix(ev: pd.DataFrame, n_users: int) -> sp.csr_matrix:
    """Kullanıcı x öğe ikili matrisi (Jaccard için)."""
    codes, _ = pd.factorize(ev["item"])
    M = sp.coo_matrix((np.ones(len(ev), dtype=np.float32), (ev["u"].values, codes)),
                      shape=(n_users, codes.max() + 1)).tocsr()
    M.data[:] = 1.0
    return M


def jaccard_pairs(M: sp.csr_matrix, a: np.ndarray, b: np.ndarray, batch=200_000) -> np.ndarray:
    sizes = np.asarray(M.sum(1)).ravel()
    inter = np.empty(len(a), dtype=np.float32)
    for s in range(0, len(a), batch):
        sl = slice(s, s + batch)
        inter[sl] = np.asarray(M[a[sl]].multiply(M[b[sl]]).sum(1)).ravel()
    union = sizes[a] + sizes[b] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def build_coordination_graph(df: pd.DataFrame, alpha=C.ALPHA, beta=C.BETA, lam=C.LAMBDA,
                             window=C.SYNC_WINDOW, min_coactions=C.MIN_COACTIONS, k=C.PAIR_NEIGHBORS):
    """Dönüş: users (orijinal id dizisi), kenar tablosu (a,b,w,...), kullanıcı bazlı eşzamanlı olay sayıları."""
    users, ev = build_events(df)
    n = len(users)
    pairs, sync_events = mine_pairs(ev, n, window, k)
    pairs = pairs[pairs.n >= min_coactions].reset_index(drop=True)
    M = item_matrix(ev, n)
    pairs["jaccard"] = jaccard_pairs(M, pairs.a.values, pairs.b.values)
    pairs["temporal"] = np.exp(-lam * pairs.dt.values)
    pairs["w"] = alpha * pairs.jaccard + beta * pairs.temporal
    return users, pairs, sync_events, ev


def to_igraph(users: np.ndarray, pairs: pd.DataFrame):
    import igraph as ig
    g = ig.Graph(n=len(users), edges=list(zip(pairs.a.tolist(), pairs.b.tolist())), directed=False)
    g.es["weight"] = pairs.w.tolist()
    g.vs["uid"] = users.tolist()
    return g
