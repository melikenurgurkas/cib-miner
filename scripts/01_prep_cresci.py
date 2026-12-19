"""Cresci-2017 (genuine + social_spambots_1) -> sadeleştirilmiş parquet.
Metin sütunu parça parça işlenir: hashtag/mention çıkarımı, URL/mention temizliği,
normalize metin özeti (hash) ve TF-IDF için kısa örnek tutulur."""
import sys, re, hashlib
from pathlib import Path
import pandas as pd, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cib_miner.config import DATA_DIR, WORK_DIR

BASE = DATA_DIR / "cresci" / "cresci-2017.csv" / "datasets_full.csv"
SETS = {"genuine_accounts": 0, "social_spambots_1": 1}
HT = re.compile(r"#(\w+)")
URL = re.compile(r"https?://\S+")
MEN = re.compile(r"@(\w+)")
USECOLS = ["id","text","user_id","retweeted_status_id","in_reply_to_status_id","timestamp"]

def proc(chunk, label):
    t = chunk["text"].fillna("")
    chunk = chunk.copy()
    chunk["hashtags"] = t.map(lambda s: " ".join(sorted(set(h.lower() for h in HT.findall(s)))))
    chunk["mentions"] = t.map(lambda s: " ".join(sorted(set(m.lower() for m in MEN.findall(s)))))
    clean = t.map(lambda s: MEN.sub("", URL.sub("", s)).strip().lower())
    chunk["is_rt"] = t.str.startswith("RT @")
    chunk["txt_hash"] = clean.map(lambda s: int(hashlib.md5(s.encode()).hexdigest()[:15], 16) if len(s) > 15 else 0)
    chunk["clean_text"] = clean.str.slice(0, 200)
    chunk["ts"] = pd.to_datetime(chunk["timestamp"], errors="coerce").dt.floor("s").astype("datetime64[s]").astype("int64")
    chunk["user_id"] = pd.to_numeric(chunk["user_id"], errors="coerce")
    chunk = chunk[chunk["user_id"].notna() & (chunk["ts"] > 0)].copy()
    chunk["rt_src"] = pd.to_numeric(chunk["retweeted_status_id"], errors="coerce").fillna(0).astype("int64")
    chunk["user_id"] = pd.to_numeric(chunk["user_id"], errors="coerce").astype("int64")
    chunk["label"] = label
    return chunk[["user_id","ts","rt_src","is_rt","txt_hash","hashtags","mentions","clean_text","label"]]

parts = []
for name, label in SETS.items():
    f = BASE / f"{name}.csv" / f"{name}.csv" / "tweets.csv"
    n = 0
    for ch in pd.read_csv(f, usecols=USECOLS, chunksize=500_000, low_memory=False, dtype=str, encoding="utf-8", encoding_errors="replace"):
        p = proc(ch, label); n += len(p); parts.append(p)
        print(name, n, flush=True)
df = pd.concat(parts, ignore_index=True)
df = df[df.ts > 0].reset_index(drop=True)
df.to_parquet(WORK_DIR / "cresci_tweets.parquet", index=False)

users = []
for name, label in SETS.items():
    u = pd.read_csv(BASE / f"{name}.csv" / f"{name}.csv" / "users.csv", low_memory=False, encoding_errors="replace")
    u["label"] = label; users.append(u)
users = pd.concat(users, ignore_index=True)
users.to_parquet(WORK_DIR / "cresci_users.parquet", index=False)
print(df.groupby("label").agg(tweets=("ts","size"), users=("user_id","nunique")))
print(len(users), users.label.value_counts().to_dict())
