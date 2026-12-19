"""Aşama 5 - Raporlama görselleri (statik, tez uyumlu). Palet: doğrulanmış kategorik slot 1-2."""
from __future__ import annotations
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

GEN, BOT = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "axes.axisbelow": True})
TR = {"mention_rate": "mention oranı", "comm_size_log": "topluluk boyutu (log)", "tfidf_overlap": "TF-IDF mesaj örtüşmesi",
      "ia_entropy": "eylemler arası süre entropisi", "sync_ratio": "eşzamanlı eylem oranı", "hour_entropy": "saat entropisi",
      "hashtag_rate": "hashtag oranı", "frac_gap_le_5s": "≤5 sn aralık oranı", "dup_text_ratio": "tekrar eden metin oranı",
      "weekday_entropy": "haftanın günü entropisi", "ia_cv": "aralık değişim katsayısı", "tweets_per_active_day": "aktif gün başına tweet"}


def legend_classes(ax, loc="best"):
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=GEN, label="Gerçek hesap"),
                       Line2D([0], [0], marker="o", ls="", color=BOT, label="Bot")], frameon=False, loc=loc)


def fig_network(g, lab, comm, path, max_edges=6000, seed=42):
    import igraph as ig
    deg = np.array(g.degree()); core = np.flatnonzero(deg > 0)
    idx = {v: i for i, v in enumerate(core)}
    es = [(idx[a], idx[b], w) for (a, b), w in zip(g.get_edgelist(), g.es["weight"])]
    es.sort(key=lambda t: -t[2]); es_draw = es[:max_edges]
    h = ig.Graph(n=len(core), edges=[(a, b) for a, b, _ in es], directed=False); h.es["weight"] = [w for *_, w in es]
    np.random.seed(seed)
    xy = np.array(h.layout_drl(weights="weight").coords)
    fig, ax = plt.subplots(figsize=(7.5, 7.5)); ax.set_axis_off(); ax.grid(False)
    for a, b, w in es_draw:
        ax.plot(xy[[a, b], 0], xy[[a, b], 1], color="#9aa0a6", lw=0.25, alpha=0.25, zorder=1)
    col = np.where(lab[core] == 1, BOT, GEN)
    ax.scatter(xy[:, 0], xy[:, 1], s=6 + 3 * np.sqrt(deg[core]), c=col, edgecolors="white", linewidths=0.4, zorder=2)
    legend_classes(ax, "lower left")
    ax.set_title("Koordinasyon grafı (bağlı çekirdek, en güçlü kenarlar)", loc="left", color=INK)
    fig.savefig(path); plt.close(fig)


def fig_heatmap(g, comm, lab, path, min_size=15):
    ed = np.array(g.get_edgelist()); w = np.array(g.es["weight"])
    sizes = pd.Series(comm).value_counts(); keep = sizes[sizes >= min_size].index.tolist()
    # bot ağı hücreleri önce, boyuta göre
    bf = pd.Series(lab).groupby(comm).mean()
    keep = sorted(keep, key=lambda c: (-bf[c], -sizes[c]))
    pos = {c: i for i, c in enumerate(keep)}
    M = np.zeros((len(keep), len(keep))); cnt = np.zeros_like(M)
    for (a, b), ww in zip(ed, w):
        ca, cb = comm[a], comm[b]
        if ca in pos and cb in pos:
            i, j = pos[ca], pos[cb]; M[i, j] += ww; cnt[i, j] += 1
            if i != j: M[j, i] += ww; cnt[j, i] += 1
    pairs = np.outer(sizes[keep].values, sizes[keep].values).astype(float)
    np.fill_diagonal(pairs, sizes[keep].values * (sizes[keep].values - 1) / 2)
    D = M / np.maximum(pairs, 1)                      # ağırlıklı yoğunluk
    fig, ax = plt.subplots(figsize=(7.2, 6.2)); ax.grid(False)
    im = ax.imshow(D, cmap="Blues", vmin=0)
    lbl = [f"H{pos[c]+1}\n(n={sizes[c]}, bot %{100*bf[c]:.0f})" for c in keep]
    ax.set_xticks(range(len(keep))); ax.set_yticks(range(len(keep)))
    ax.set_xticklabels(lbl, rotation=90, fontsize=7); ax.set_yticklabels(lbl, fontsize=7)
    for i in range(len(keep)):
        for j in range(len(keep)):
            if D[i, j] > 0.02: ax.text(j, i, f"{D[i,j]:.2f}", ha="center", va="center", fontsize=6.5,
                                      color="white" if D[i, j] > D.max() * 0.55 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("ortalama çift başına kenar ağırlığı (yoğunluk)")
    ax.set_title("Koordinasyon ısı haritası: topluluklar arası/içi bağ yoğunluğu", loc="left", fontsize=10.5)
    fig.savefig(path); plt.close(fig)
    return pd.DataFrame(D, index=[f"H{i+1}" for i in range(len(keep))], columns=[f"H{i+1}" for i in range(len(keep))])


def fig_temporal(pairs, lab, feat, path):
    a, b = pairs.a.values, pairs.b.values
    bb = (lab[a] == 1) & (lab[b] == 1); gg = (lab[a] == 0) & (lab[b] == 0)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    bins = np.linspace(0, 30, 16)
    for m, c, n in ((gg, GEN, "Gerçek–gerçek"), (bb, BOT, "Bot–bot")):
        ax[0].hist(pairs.dt.values[m], bins=bins, density=True, histtype="stepfilled", color=c, alpha=0.35, label=n)
        ax[0].hist(pairs.dt.values[m], bins=bins, density=True, histtype="step", color=c, lw=1.6)
    ax[0].set_xlabel("ortalama eşzamanlılık farkı Δt (sn)"); ax[0].set_ylabel("yoğunluk"); ax[0].legend(frameon=False)
    ax[0].set_title("Kenar başına zaman farkı (≤30 sn pencere)", loc="left", fontsize=10)
    for l, c in ((0, GEN), (1, BOT)):
        v = feat.loc[feat.label == l, "sync_ratio"].values
        ax[1].hist(np.clip(v, 0, 0.3), bins=np.linspace(0, 0.3, 31), density=True, histtype="stepfilled", color=c, alpha=0.35)
        ax[1].hist(np.clip(v, 0, 0.3), bins=np.linspace(0, 0.3, 31), density=True, histtype="step", color=c, lw=1.6)
    ax[1].set_xlabel("eşzamanlı eylem oranı (kullanıcı başına, ≥0,3 kırpıldı)"); ax[1].set_title("Hesap başına eşzamanlılık", loc="left", fontsize=10)
    ax[1].set_yscale("log")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_roc_pr(y, p, path, title=""):
    from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
    fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.7))
    ax[0].plot(fpr, tpr, color=BOT, lw=2); ax[0].plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--")
    ax[0].set_xlabel("yanlış pozitif oranı"); ax[0].set_ylabel("doğru pozitif oranı")
    ax[0].set_title(f"ROC (AUC = {roc_auc_score(y, p):.3f})", loc="left", fontsize=10)
    ax[1].plot(rc, pr, color=BOT, lw=2); ax[1].set_ylim(0.5, 1.02)
    ax[1].set_xlabel("duyarlılık (recall)"); ax[1].set_ylabel("kesinlik (precision)")
    ax[1].set_title(f"Precision–Recall (AP = {average_precision_score(y, p):.3f})", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_ablation(abl, path, key="cv5"):
    names = list(abl.keys()); f1 = [abl[n][key]["f1"] for n in names]; auc = [abl[n][key]["roc_auc"] for n in names]
    fig, ax = plt.subplots(figsize=(7.6, 3.8)); x = np.arange(len(names)); w = 0.38
    ax.bar(x - w / 2, f1, w - 0.04, color=BOT, label="F1"); ax.bar(x + w / 2, auc, w - 0.04, color=GEN, label="ROC-AUC")
    ax.set_xticks(x); ax.set_xticklabels([f"{n}\n({abl[n]['n_features']} öz.)" for n in names], fontsize=7.5)
    ax.set_ylim(0.9, 1.0); ax.set_ylabel("skor (5-kat çapraz doğrulama)"); ax.legend(frameon=False, ncol=2, loc="lower right")
    for i, (a, b) in enumerate(zip(f1, auc)):
        ax.text(i - w / 2, a + 0.001, f"{a:.3f}", ha="center", fontsize=7, color=INK2); ax.text(i + w / 2, b + 0.001, f"{b:.3f}", ha="center", fontsize=7, color=INK2)
    fig.savefig(path); plt.close(fig)


def fig_shap(model, Xte, path_bar, path_bee):
    import shap
    ex = shap.TreeExplainer(model); sv = ex(Xte)
    vals = sv.values if sv.values.ndim == 2 else sv.values[:, :, 1]
    imp = pd.Series(np.abs(vals).mean(0), index=Xte.columns).sort_values()
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.barh([TR.get(c, c) for c in imp.index], imp.values, color=BOT, height=0.62); ax.set_xlabel("ortalama |SHAP değeri| (log-odds)")
    ax.grid(axis="y", visible=False); fig.savefig(path_bar); plt.close(fig)
    order = imp.index[::-1]; fig, ax = plt.subplots(figsize=(7.2, 4.6)); rng = np.random.default_rng(0)
    for r, c in enumerate(order):
        j = list(Xte.columns).index(c); v = vals[:, j]; f = Xte[c].values
        q = (pd.Series(f).rank(pct=True).values)
        ax.scatter(v, r + rng.uniform(-0.25, 0.25, len(v)), c=q, cmap="coolwarm", s=7, alpha=0.8, linewidths=0)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([TR.get(c, c) for c in order]); ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("SHAP değeri (bot olasılığına etkisi, log-odds)"); ax.grid(axis="y", visible=False)
    sm = plt.cm.ScalarMappable(cmap="coolwarm"); cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02); cb.set_ticks([0, 1]); cb.set_ticklabels(["düşük", "yüksek"]); cb.set_label("öznitelik değeri")
    fig.savefig(path_bee); plt.close(fig)
    return pd.DataFrame({"feature": imp.index[::-1], "mean_abs_shap": imp.values[::-1]})
