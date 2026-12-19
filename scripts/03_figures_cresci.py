import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from cib_miner import config as C, viz, features as F
from cib_miner.graph import to_igraph
from cib_miner.classify import lgbm
from sklearn.model_selection import train_test_split
OUT = C.OUT_DIR / "figures"; OUT.mkdir(exist_ok=True)
feat = pd.read_parquet(C.WORK_DIR / "cresci_features.parquet"); pairs = pd.read_parquet(C.WORK_DIR / "cresci_pairs.parquet")
R = json.load(open(C.OUT_DIR / "metrics_cresci.json"))
users = feat.user_id.values; lab = feat.label.values; comm = feat.louvain.values
g = to_igraph(users, pairs)
viz.fig_network(g, lab, comm, OUT / "fig1_koordinasyon_grafi.png")
D = viz.fig_heatmap(g, comm, lab, OUT / "fig2_koordinasyon_isi_haritasi.png"); D.to_csv(C.OUT_DIR / "heatmap_matrix.csv")
viz.fig_temporal(pairs, lab, feat, OUT / "fig3_zamansal_senkronizasyon.png")
d = np.load(C.WORK_DIR / "p_sel_test.npy"); viz.fig_roc_pr(d[:, 2].astype(int), d[:, 1], OUT / "fig4_roc_pr.png")
viz.fig_ablation(R["ablation"], OUT / "fig5_ablasyon.png")
tr, te = train_test_split(np.arange(len(lab)), test_size=0.25, stratify=lab, random_state=C.SEED)
sel = R["feature_reduction"]["selected"]
m = lgbm().fit(feat.iloc[tr][sel], lab[tr])
sh = viz.fig_shap(m, feat.iloc[te][sel], OUT / "fig6_shap_bar.png", OUT / "fig7_shap_ozet.png"); sh.to_csv(C.OUT_DIR / "shap_importance.csv", index=False)
print(sh)
