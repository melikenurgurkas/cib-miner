"""TwiBot-20 genelleme deneyi (zaman damgası yok -> W_ij = Jaccard(H_i,H_j); beta=0).
H_u = hashtag + mention hedefi + RT kaynağı + takip/takipçi komşuları. Resmi train/test bölünmesi."""
import sys, json, re, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, scipy.sparse as sp
from cib_miner import config as C, features as F
from cib_miner.graph import to_igraph
from cib_miner.community import louvain_by_component, njw_silhouette_by_component
from cib_miner.classify import lgbm, metrics, cv_oof
from sklearn.feature_extraction.text import TfidfVectorizer
HT = re.compile(r"#(\w+)"); MEN = re.compile(r"@(\w+)"); URL = re.compile(r"https?://\S+")
BASE = C.DATA_DIR / "twibot"
def num(x):
    try: return float(str(x).strip())
    except Exception: return np.nan
recs = []
for split in ("train", "dev", "test"):
    for a in json.load(open(BASE / f"{split}.json")):
        if str(a.get("label")).strip() not in ("0", "1"): continue
        p = a["profile"]; tw = [t for t in (a.get("tweet") or []) if isinstance(t, str)]
        nb = a.get("neighbor") or {}
        items = set()
        rt = 0; hts = 0; mens = 0; urls = 0; texts = []
        for t in tw:
            h = HT.findall(t); m = MEN.findall(t)
            items.update("h:" + x.lower() for x in h); items.update("m:" + x.lower() for x in m)
            rt += t.startswith("RT @"); hts += bool(h); mens += bool(m); urls += bool(URL.search(t))
            texts.append(MEN.sub("", URL.sub("", t)).strip().lower()[:200])
        for k in ("following", "follower"):
            items.update("n:" + str(x) for x in (nb.get(k) or []))
        n = max(len(tw), 1)
        desc = str(p.get("description", "")).strip(); sn = str(p.get("screen_name", "")).strip()
        recs.append(dict(split=split, label=int(str(a["label"]).strip()), uid=str(a["ID"]).strip(), items=items, texts=texts,
            n_tw=len(tw), rt_ratio=rt / n, hashtag_rate=hts / n, mention_rate=mens / n, url_rate=urls / n,
            dup_text_ratio=1 - len(set(texts)) / n if tw else 0.0, avg_len=np.mean([len(t) for t in tw]) if tw else 0.0,
            n_nb=len(nb.get("following") or []) + len(nb.get("follower") or []),
            p_statuses=np.log1p(num(p.get("statuses_count"))), p_followers=np.log1p(num(p.get("followers_count"))),
            p_friends=np.log1p(num(p.get("friends_count"))), p_favourites=np.log1p(num(p.get("favourites_count"))),
            p_listed=np.log1p(num(p.get("listed_count"))),
            p_ff_ratio=np.log1p(num(p.get("followers_count"))) - np.log1p(num(p.get("friends_count"))),
            p_default_profile=float(str(p.get("default_profile")).strip() == "True"), p_geo=float(str(p.get("geo_enabled")).strip() == "True"),
            p_verified=float(str(p.get("verified")).strip() == "True"), p_desc_len=len(desc) if desc != "None" else 0,
            p_name_len=len(sn), p_digit_ratio=sum(c.isdigit() for c in sn) / max(len(sn), 1)))
    print(split, len(recs), flush=True)
df = pd.DataFrame(recs); n = len(df); print("kullanıcı", n, df.label.mean())
# --- graf: ortak öğe (<=100 kullanıcıda geçen) -> Jaccard
vocab = {}; rows = []; cols = []
for i, its in enumerate(df["items"]):
    for it in its:
        rows.append(i); cols.append(vocab.setdefault(it, len(vocab)))
M = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, len(vocab)))
dfreq = np.asarray(M.sum(0)).ravel(); M = M[:, np.flatnonzero((dfreq >= 2) & (dfreq <= 100))]
S = (M @ M.T).tocoo(); sz = np.asarray(M.sum(1)).ravel()
m = (S.row < S.col) & (S.data >= 2)
a, b, inter = S.row[m], S.col[m], S.data[m]
pairs = pd.DataFrame({"a": a, "b": b, "w": inter / (sz[a] + sz[b] - inter), "n": inter, "dt": 15.0})
print("kenar", len(pairs), flush=True)
g = to_igraph(np.arange(n), pairs)
comm, Q = louvain_by_component(g)
topo = F.topological_features(g, comm, betweenness_cutoff=8)
# TF-IDF örtüşme
samp = [(i, t) for i, ts in enumerate(df["texts"]) for t in ts[:40] if len(t) > 3]
ui = np.array([i for i, _ in samp]); Xt = TfidfVectorizer(max_features=20000, min_df=3, sublinear_tf=True).fit_transform([t for _, t in samp])
ov = np.zeros(n); bd = np.flatnonzero(np.r_[True, ui[1:] != ui[:-1], True])
for s, e in zip(bd[:-1], bd[1:]):
    k = e - s
    if k >= 2:
        B = Xt[s:e]; Sm = (B @ B.T).toarray(); ov[ui[s]] = (Sm.sum() - np.trace(Sm)) / (k * (k - 1))
df["tfidf_overlap"] = ov
CONT = ["rt_ratio", "hashtag_rate", "mention_rate", "url_rate", "dup_text_ratio", "avg_len", "tfidf_overlap", "n_tw", "n_nb"]
TOPO = [c for c in F.TOPO]
PROF = F.PROF
X = pd.concat([topo.reset_index(drop=True), df[CONT + PROF].reset_index(drop=True)], axis=1).replace([np.inf, -np.inf], np.nan).fillna(0)
y = df.label.values; tr = np.flatnonzero(df.split.isin(["train", "dev"]).values); te = np.flatnonzero((df.split == "test").values)
sets = {"Yalnızca profil (baz çizgi)": PROF, "İçerik": CONT, "Topolojik (graf)": TOPO, "İçerik + topolojik": CONT + TOPO,
        "Profil + içerik": PROF + CONT, "Tümü (profil+içerik+graf)": PROF + CONT + TOPO}
abl = {}
for name, cols in sets.items():
    mdl = lgbm().fit(X.iloc[tr][cols], y[tr]); p = mdl.predict_proba(X.iloc[te][cols])[:, 1]
    abl[name] = {"n_features": len(cols), "test": metrics(y[te], p)}
    print(name, {k: round(v, 3) for k, v in abl[name]["test"].items()}, flush=True)
sil_tab, sil_w = njw_silhouette_by_component(g, comm)
R = {"dataset": "TwiBot-20 (resmi train+dev -> test)", "n_users": int(n), "n_bots": int(y.sum()), "n_edges": int(len(pairs)),
     "n_train": int(len(tr)), "n_test": int(len(te)), "louvain_communities": int(len(set(comm))), "louvain_modularity": float(Q),
     "isolated_nodes": int((np.array(g.degree()) == 0).sum()), "njw_silhouette_weighted": sil_w,
     "ablation": abl, "note": "zaman damgası yok: W=Jaccard (beta=0); komşu listeleri seyrek (~10/hesap)"}
json.dump(R, open(C.OUT_DIR / "metrics_twibot.json", "w"), indent=1, ensure_ascii=False, default=float)
X.assign(label=y, split=df.split.values, comm=comm).to_parquet(C.WORK_DIR / "twibot_features.parquet")
