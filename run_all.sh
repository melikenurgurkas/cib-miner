#!/usr/bin/env bash
# Tüm deneyleri sırayla çalıştırır. Veri yolları: README.md > "Veri setleri"
set -euo pipefail
python scripts/01_prep_cresci.py            # Cresci-2017 -> work/*.parquet
python scripts/02_run_cresci.py             # graf + öznitelik + topluluk + sınıflandırma  -> outputs/metrics_cresci.json
python scripts/03_figures_cresci.py         # şekiller + SHAP                               -> outputs/figures/
python scripts/04_benchmark_scale.py 50000  # 50 bin düğüm ölçek testi                      -> outputs/benchmark_scale.json
python scripts/05_twibot.py                 # TwiBot-20 genelleme                           -> outputs/metrics_twibot.json
python scripts/06_troll_case_study.py data/tweets.csv   # Rus troll vaka çalışması
