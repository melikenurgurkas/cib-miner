"""Ölçek benchmark'ı (PRD KPI: >=50.000 düğümlü alt graf için öznitelik çıkarımı + kümeleme < 3 dk).
Cresci kullanıcıları, zaman ekseninde 10 yıl kaydırılarak kopyalanır (kopyalar arası eşzamanlılık oluşmaz).
Yalnızca HIZ ölçer; doğruluk iddiası taşımaz. Bellek için tweetlerin 30 sn'lik zaman kovalarının 1/16'i tutulur (eşzamanlı eylemler bozulmaz)."""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from cib_miner import config as C, features as F
from cib_miner.graph import build_coordination_graph, to_igraph
from cib_miner.community import louvain_by_component
target = int(sys.argv[1]) if len(sys.argv) > 1 else 50000
df = pd.read_parquet(C.WORK_DIR / "cresci_tweets.parquet")
# 30 sn'lik zaman kovalarının 1/16'i tutulur: kovadaki tüm eşzamanlı eylemler korunur (kenar yapısı korunur).
df = df[((df.ts // 30) * 2654435761 % 2**32) % 16 == 0]
df = df.assign(clean_text=df.clean_text.str.slice(0, 60)).drop(columns=["mentions"]).assign(mentions="")
nu = df.user_id.nunique(); reps = int(np.ceil(target / nu))
parts = [df.assign(user_id=df.user_id + r * 10**10, ts=df.ts + r * 315_360_000) for r in range(reps)]
big = pd.concat(parts, ignore_index=True); n_users = big.user_id.nunique()
print("kullanıcı:", n_users, "tweet:", len(big), flush=True)
T = {}; t0 = time.time(); t = t0
def tick(k):
    global t; now = time.time(); T[k] = round(now - t, 1); t = now; print(k, T[k], flush=True)
users, pairs, sync, ev = build_coordination_graph(big); tick("graf_insa"); g = to_igraph(users, pairs)
comm, Q = louvain_by_component(g); tick("louvain")
topo = F.topological_features(g, comm, betweenness_cutoff=8); tick("topolojik")
temp = F.temporal_features(big, users, sync); tick("zamansal")
cont = F.content_features(big, users, sample=10, max_features=5000); tick("icerik")
total = round(time.time() - t0, 1)
R = {"n_nodes": int(n_users), "n_tweets": int(len(big)), "n_edges": int(len(pairs)), "n_communities": int(len(set(comm))),
     "stage_seconds": T, "total_seconds": total, "kpi_under_180s": bool(total < 180),
     "notes": "betweenness cutoff=8 (yaklaşık); içerik örneklem=10 tweet/kullanıcı, 5000 TF-IDF terimi; 2 CPU çekirdeği"}
json.dump(R, open(C.OUT_DIR / "benchmark_scale.json", "w"), indent=1); print(json.dumps(R, indent=1))

# --- B) Tam yoğunlukta graf-aşaması stres testi: gerçek koordinasyon grafı kopyalanır
pr = pd.read_parquet(C.WORK_DIR / "cresci_pairs.parquet"); n0 = int(max(pr.a.max(), pr.b.max()) + 1)
nodes0 = len(pd.read_parquet(C.WORK_DIR / "cresci_features.parquet", columns=["user_id"]))
reps = int(np.ceil(target / nodes0))
P2 = pd.concat([pr.assign(a=pr.a + r * nodes0, b=pr.b + r * nodes0) for r in range(reps)], ignore_index=True)
N2 = nodes0 * reps; t = time.time(); T2 = {}
g2 = to_igraph(np.arange(N2), P2); T2["graf_nesnesi"] = round(time.time() - t, 1); t = time.time()
c2, Q2 = louvain_by_component(g2); T2["louvain"] = round(time.time() - t, 1); t = time.time()
f2 = F.topological_features(g2, c2, betweenness_cutoff=8); T2["topolojik"] = round(time.time() - t, 1)
R["stres_testi_tam_yogunluk"] = {"n_nodes": int(N2), "n_edges": int(len(P2)), "stage_seconds": T2, "total_seconds": round(sum(T2.values()), 1)}
R["upper_bound_total_seconds"] = round(T["graf_insa"] + T["zamansal"] + T["icerik"] + sum(T2.values()), 1)
R["upper_bound_under_180s"] = bool(R["upper_bound_total_seconds"] < 180)
json.dump(R, open(C.OUT_DIR / "benchmark_scale.json", "w"), indent=1); print(json.dumps(R["stres_testi_tam_yogunluk"], indent=1), R["upper_bound_total_seconds"])
