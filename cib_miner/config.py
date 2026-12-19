"""Merkezi yapılandırma (PRD Aşama 2-4 parametreleri)."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("CIB_DATA_DIR", ROOT / "data"))
WORK_DIR = Path(os.environ.get("CIB_WORK_DIR", ROOT / "work"))
OUT_DIR = Path(os.environ.get("CIB_OUT_DIR", ROOT / "outputs"))
for d in (WORK_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Kenar ağırlığı: W_ij = ALPHA * Jaccard(H_i,H_j) + BETA * exp(-LAMBDA * dt_ij)
ALPHA = 0.5
BETA = 0.5
LAMBDA = 1.0 / 30.0        # saniye^-1 ; 30 sn'lik senkronizasyon penceresi (PRD)
SYNC_WINDOW = 30           # saniye
PAIR_NEIGHBORS = 15        # her olay için zaman sıralı en fazla k sonraki olay
MIN_COACTIONS = 2          # kenar için asgari ortak/eşzamanlı eylem
SEED = 42
