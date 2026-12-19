"""Uçtan uca CIB-Miner hattı - Cresci-2017 (genuine vs social_spambots_1)."""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from cib_miner import config as C
from cib_miner.graph import build_coordination_graph, to_igraph
from cib_miner.community import louvain, louvain_by_component, njw_silhouette_by_component, infomap, spectral_embedding, silhouette, community_table
from cib_miner import features as F
from cib_miner.classify import *
from sklearn.model_selection import train_test_split

T = {}; t0 = time.time()
def tick(k): T[k] = round(time.time() - t0, 2)

df = pd.read_parquet(C.WORK_DIR / "cresci_tweets.parquet")
udf = pd.read_parquet(C.WORK_DIR / "cresci_users.parquet")
tick("yukleme")
users, pairs, sync, ev = build_coordination_graph(df)
g = to_igraph(users, pairs); tick("graf_insa")
lab = df.drop_duplicates("user_id").set_index("user_id").label.reindex(users).values.astype(int)

comm, Q = louvain_by_component(g); tick("louvain")
comm_im, Q_im = infomap(g); tick("infomap")
topo = F.topological_features(g, comm); tick("topolojik")
temp = F.temporal_features(df, users, sync); tick("zamansal")
cont = F.content_features(df, users); tick("icerik")
prof = F.profile_features(udf, users)
X = pd.concat([topo, temp.reset_index(drop=True), cont.reset_index(drop=True)], axis=1).replace([np.inf, -np.inf], np.nan).fillna(0)
P = prof.fillna(prof.median())
feat = X.copy(); feat.insert(0, "user_id", users); feat["label"] = lab; feat["louvain"] = comm; feat["infomap"] = comm_im
feat = pd.concat([feat, P], axis=1); feat.to_parquet(C.WORK_DIR / "cresci_features.parquet")
pairs.to_parquet(C.WORK_DIR / "cresci_pairs.parquet")

R = {"dataset": "Cresci-2017 (genuine_accounts vs social_spambots_1)",
     "n_users": int(len(users)), "n_bots": int(lab.sum()), "n_genuine": int((lab == 0).sum()),
     "n_tweets": int(len(df)), "n_edges": int(len(pairs)), "louvain_communities": int(len(set(comm))),
     "louvain_modularity": float(Q), "infomap_communities": int(len(set(comm_im))), "infomap_modularity": float(Q_im),
     "timings_sec": T}

# --- Topluluk kalitesi
Xz = StandardScaler().fit_transform(X[F.CIB])
sil_tab, sil_w = njw_silhouette_by_component(g, comm)
sil_tab.to_csv(C.OUT_DIR / "silhouette_by_component.csv", index=False)
bots_comp = sil_tab.sort_values("n_nodes", ascending=False)
core = np.flatnonzero(np.array(g.degree()) > 0)
R["silhouette"] = {"njw_weighted_avg_components_ge10": sil_w, "per_component": sil_tab.to_dict("records"),
                   "feature_space_core_louvain": silhouette(Xz[core], comm[core]),
                   "feature_space_bot_vs_genuine": silhouette(Xz, lab)}
cc = np.array(g.connected_components().membership); sz = np.bincount(cc)
big = int(np.argmax(sz)); R["bot_network"] = {"largest_component_nodes": int(sz[big]), "largest_component_bot_fraction": float(lab[cc == big].mean()),
                                              "bots_in_largest_component_pct": float(100 * lab[cc == big].sum() / lab.sum()),
                                              "n_components_ge10": int((sz >= 10).sum())}
ct = community_table(comm, pairs, lab); ct.to_csv(C.OUT_DIR / "community_table.csv")
bigc = ct[ct["size"] >= 5]
from sklearn.metrics import roc_auc_score as auc
R["community"] = {"n_ge5": int(len(bigc)), "n_bot_cells_ge5": int((bigc.bot_frac > 0.5).sum()), "coord_score_auc_vs_bot_fraction": float(auc((bigc.bot_frac > 0.5).astype(int), bigc.coord_score)),
                  "purity_mean_weighted": float((np.maximum(ct.bot_frac, 1 - ct.bot_frac) * ct["size"]).sum() / ct["size"].sum()),
                  "isolated_nodes": int((np.array(g.degree()) == 0).sum()),
                  "isolated_bot_rate": float(lab[np.array(g.degree()) == 0].mean()) if (np.array(g.degree()) == 0).any() else None}
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
R["community"]["ARI_louvain_vs_label"] = float(adjusted_rand_score(lab, comm)); R["community"]["NMI_louvain_vs_label"] = float(normalized_mutual_info_score(lab, comm))

# --- Sınıflandırma: 75/25 dışarıda bırakma + 5-kat CV
tr, te = train_test_split(np.arange(len(lab)), test_size=0.25, stratify=lab, random_state=C.SEED)
sets = {"Yalnızca profil (baz çizgi)": F.PROF, "Topolojik": F.TOPO, "Zamansal": F.TEMP, "İçerik": F.CONT,
        "CIB (tümü)": F.CIB, "CIB + profil": F.CIB + F.PROF}
Xall = pd.concat([X, P], axis=1)
abl = {}
for name, cols in sets.items():
    m = lgbm().fit(Xall.iloc[tr][cols], lab[tr]); p = m.predict_proba(Xall.iloc[te][cols])[:, 1]
    oof = cv_oof(Xall[cols], lab)
    abl[name] = {"n_features": len(cols), "holdout": metrics(lab[te], p), "cv5": metrics(lab, oof)}
R["ablation"] = abl
# Öznitelik seçimi (yalnızca eğitimde) -> %60 sadeleştirme
sel, imp = select_features(X.iloc[tr], lab[tr], keep_ratio=0.4)
m_sel = lgbm().fit(X.iloc[tr][sel], lab[tr]); p_sel = m_sel.predict_proba(X.iloc[te][sel])[:, 1]
oof_sel = cv_oof(X[sel], lab)
R["feature_reduction"] = {"full_n": len(F.CIB), "selected_n": len(sel), "reduction_pct": 100 * (1 - len(sel) / len(F.CIB)),
                          "selected": sel, "holdout": metrics(lab[te], p_sel), "cv5": metrics(lab, oof_sel),
                          "holdout_prevalence10": prevalence_eval(lab[te], p_sel)}
m_full = lgbm().fit(X.iloc[tr][F.CIB], lab[tr]); p_full = m_full.predict_proba(X.iloc[te][F.CIB])[:, 1]
R["full_model_holdout_prevalence10"] = prevalence_eval(lab[te], p_full)
R["isolation_forest_prev10"] = isolation_forest_eval(X[sel], lab)
R["isolation_forest_prev10_allfeat"] = isolation_forest_eval(X[F.CIB], lab)
tick("modelleme")
np.save(C.WORK_DIR / "p_sel_test.npy", np.c_[te, p_sel, lab[te]])
np.save(C.WORK_DIR / "oof_sel.npy", oof_sel)
imp.to_csv(C.OUT_DIR / "feature_importance_gain.csv")
json.dump(R, open(C.OUT_DIR / "metrics_cresci.json", "w"), indent=1, ensure_ascii=False, default=float)
print(json.dumps(R, indent=1, ensure_ascii=False, default=float)[:6000])
