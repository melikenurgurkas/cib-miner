"""Aşama 4 - Topluluk tespiti (Louvain / Infomap) ve koordinasyon skoru."""
from __future__ import annotations
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from sklearn.metrics import silhouette_score
from . import config as C


def louvain(g, resolution=1.0, seed=C.SEED):
    import random; random.seed(seed)
    import igraph as ig
    part = g.community_multilevel(weights="weight", resolution=resolution)
    return np.array(part.membership), part.modularity


def louvain_by_component(g, resolution=1.0, seed=C.SEED):
    """Louvain'i bağlantılı bileşen bazında çalıştırır (izole düğümler tekil topluluk olur).
    Bileşenler arasında kenar olmadığından küresel optimum ile eşdeğerdir ve izole düğümlerin
    kümeleri çökertmesini önler. Dönüş: etiketler, global modülerlik."""
    import random; random.seed(seed)
    mem = np.array(g.connected_components().membership)
    labels = np.full(g.vcount(), -1, dtype=int); nxt = 0
    for cid in np.unique(mem):
        nodes = np.flatnonzero(mem == cid)
        if len(nodes) == 1:
            labels[nodes] = nxt; nxt += 1; continue
        sub = g.induced_subgraph(nodes.tolist())
        part = sub.community_multilevel(weights="weight", resolution=resolution)
        lab = np.array(part.membership)
        labels[nodes] = lab + nxt; nxt += lab.max() + 1
    return labels, g.modularity(labels.tolist(), weights="weight") if g.ecount() else 0.0


def njw_silhouette_by_component(g, labels, min_nodes=10):
    """Her bağlantılı bileşende NJW spektral gömme (boyut = topluluk sayısı) + Silhouette.
    Önceden sabitlenmiş protokol: serbest parametre yok. Dönüş: bileşen tablosu + düğüm-ağırlıklı ortalama."""
    mem = np.array(g.connected_components().membership); rows = []
    for cid in np.unique(mem):
        nodes = np.flatnonzero(mem == cid)
        if len(nodes) < min_nodes: continue
        sub = g.induced_subgraph(nodes.tolist()); lab = labels[nodes]
        k = len(np.unique(lab))
        if k < 2 or k >= len(nodes) - 2: continue
        rows.append(dict(component=int(cid), n_nodes=len(nodes), n_edges=sub.ecount(), k=k,
                         silhouette=silhouette(spectral_embedding(sub, k), lab)))
    t = pd.DataFrame(rows)
    wavg = float((t.silhouette * t.n_nodes).sum() / t.n_nodes.sum()) if len(t) else float("nan")
    return t, wavg


def infomap(g, seed=C.SEED):
    import random; random.seed(seed)
    part = g.community_infomap(edge_weights="weight")
    return np.array(part.membership), part.modularity


def spectral_embedding(g, k=8):
    """Normalize Laplasyenin en küçük özvektörleri (satır-normalize) -> graf gömme uzayı."""
    n = g.vcount()
    if g.ecount() == 0:
        return np.zeros((n, k))
    ed = np.array(g.get_edgelist()); w = np.array(g.es["weight"])
    A = sp.coo_matrix((np.r_[w, w], (np.r_[ed[:, 0], ed[:, 1]], np.r_[ed[:, 1], ed[:, 0]])), shape=(n, n)).tocsr()
    d = np.asarray(A.sum(1)).ravel(); d[d == 0] = 1
    Dm = sp.diags(1 / np.sqrt(d))
    L = Dm @ A @ Dm
    vals, vecs = spl.eigsh(L, k=min(k, n - 2), which="LA")
    X = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    return X


def silhouette(X, labels, sample=5000, seed=C.SEED):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= len(labels):
        return float("nan")
    return float(silhouette_score(X, labels, sample_size=min(sample, len(labels)) if len(labels) > sample else None,
                                  random_state=seed))


def community_table(labels, pairs, users_label=None, ia_gap=None):
    """Topluluk başına koordinasyon göstergeleri.
    Düşük zaman farkı varyansı + yüksek ortalama kenar ağırlığı + yüksek yoğunluk => 'Koordineli Kampanya'."""
    lab = np.asarray(labels)
    a, b = pairs.a.values, pairs.b.values
    intra = lab[a] == lab[b]
    E = pairs[intra].assign(c=lab[a][intra])
    size = pd.Series(lab).value_counts().rename("size")
    t = E.groupby("c").agg(n_edges=("w", "size"), mean_w=("w", "mean"), mean_dt=("dt", "mean"),
                           var_dt=("dt", "var"), coactions=("n", "sum"))
    t = size.to_frame().join(t).fillna({"n_edges": 0, "mean_w": 0, "coactions": 0})
    t["density"] = t.n_edges / np.maximum(t["size"] * (t["size"] - 1) / 2, 1)
    t["mean_dt"] = t.mean_dt.fillna(C.SYNC_WINDOW); t["var_dt"] = t.var_dt.fillna(C.SYNC_WINDOW ** 2 / 12)
    # PRD Aşama 4: yüksek yoğunluk + yüksek ortalama kenar ağırlığı + düşük zaman farkı varyansı
    std_dt = np.sqrt(t.var_dt)
    tight = 1.0 / (1.0 + std_dt / 10.0)                    # 10 sn: pencere (30 sn) üçte biri
    t["coord_score"] = t.density * t.mean_w * tight
    t.loc[t["size"] < 5, "coord_score"] = 0.0              # <5 üyeli gruplar kampanya sayılmaz
    if users_label is not None:
        t["bot_frac"] = pd.Series(users_label).groupby(lab).mean()
    return t.sort_values("coord_score", ascending=False)
