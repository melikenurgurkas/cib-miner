"""Vaka çalışması: Rus troll tweet'leri (Kaggle 'russian-troll-tweets'; etiketsiz, hepsi IRA hesabı).
Denetimsiz hücre keşfi: koordinasyon grafı + Louvain + koordinasyon skoru. Doğruluk iddiası yoktur."""
import sys, re, hashlib, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from cib_miner import config as C, viz
from cib_miner.graph import build_coordination_graph, to_igraph
from cib_miner.community import louvain_by_component, community_table, njw_silhouette_by_component
src = sys.argv[1]
raw = pd.read_csv(src, low_memory=False, usecols=["user_key", "created_str", "text", "hashtags", "retweeted_status_id"])
raw = raw.dropna(subset=["user_key", "created_str"])
URL = re.compile(r"https?://\S+"); MEN = re.compile(r"@(\w+)")
t = raw.text.fillna("")
ts = pd.to_datetime(raw.created_str, errors="coerce").dt.floor("s").astype("datetime64[s]").astype("int64")
clean = t.map(lambda s: MEN.sub("", URL.sub("", s)).strip().lower())
df = pd.DataFrame({"user_id": pd.factorize(raw.user_key)[0], "ts": ts.values,
                   "rt_src": pd.to_numeric(raw.retweeted_status_id, errors="coerce").fillna(0).astype("int64").values,
                   "txt_hash": clean.map(lambda s: int(hashlib.md5(s.encode()).hexdigest()[:15], 16) if len(s) > 15 else 0).values,
                   "hashtags": raw.hashtags.fillna("[]").map(lambda s: " ".join(sorted(set(h.lower() for h in re.findall(r'"([^"]+)"', s))))).values})
name = pd.Series(raw.user_key.values, index=df.user_id.values).groupby(level=0).first()
df = df[df.ts > 0]
users, pairs, sync, ev = build_coordination_graph(df)
g = to_igraph(users, pairs); comm, Q = louvain_by_component(g)
ct = community_table(comm, pairs); sil, silw = njw_silhouette_by_component(g, comm)
deg = np.array(g.degree()); sizes = np.bincount(comm)
R = {"n_accounts": int(len(users)), "n_tweets": int(len(df)), "n_edges": int(len(pairs)), "isolated": int((deg == 0).sum()),
     "communities": int(len(sizes)), "communities_ge5": int((sizes >= 5).sum()), "modularity": float(Q), "njw_silhouette_weighted": silw,
     "top_cells": ct[ct["size"] >= 5].head(8).reset_index().rename(columns={"index": "community"}).round(4).to_dict("records")}
ht = df[df.hashtags != ""].assign(c=lambda d: pd.Series(comm, index=users).reindex(d.user_id).values)
top_ht = {}
for c in [r["community"] for r in R["top_cells"][:5]]:
    s = ht[ht.c == c].hashtags.str.split().explode().value_counts().head(5)
    top_ht[int(c)] = s.to_dict()
R["top_cell_hashtags"] = top_ht
json.dump(R, open(C.OUT_DIR / "metrics_troll_case.json", "w"), indent=1, ensure_ascii=False, default=float)
print(json.dumps(R, indent=1, ensure_ascii=False, default=float)[:3500])
lab0 = np.zeros(len(users), dtype=int)
viz.fig_network(g, lab0, comm, C.OUT_DIR / "figures" / "fig8_troll_vaka_grafi.png", max_edges=5000)
