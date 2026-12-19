# CIB-Miner — Deney Sonuçları

## 1. Cresci-2017 (genuine_accounts vs social_spambots_1)

2074 hesap (991 bot, 1083 gerçek), 4,449,395 tweet, 18,487 kenar; Louvain 690 topluluk (Q=0.549), Infomap Q=0.510.
En büyük bağlantılı bileşen: 930 hesap, bot oranı %100; botların %93.8'i tek bileşende.

### Ablasyon (LightGBM)

| Öznitelik kümesi | #öz. | Hold-out F1 | Hold-out AUC | 5-kat F1 | 5-kat AUC |
|---|---|---|---|---|---|
| Yalnızca profil (baz çizgi) | 12 | 0.974 | 0.992 | 0.976 | 0.990 |
| Topolojik | 13 | 0.965 | 0.982 | 0.968 | 0.981 |
| Zamansal | 13 | 0.980 | 0.987 | 0.976 | 0.988 |
| İçerik | 5 | 0.974 | 0.992 | 0.977 | 0.992 |
| CIB (tümü) | 31 | 0.978 | 0.994 | 0.982 | 0.994 |
| CIB + profil | 43 | 0.982 | 0.995 | 0.983 | 0.993 |

Seçilen 12 öznitelik (%61.3 sadeleşme): mention_rate, comm_size_log, tfidf_overlap, ia_entropy, sync_ratio, hour_entropy, hashtag_rate, frac_gap_le_5s, dup_text_ratio, weekday_entropy, ia_cv, tweets_per_active_day
Hold-out F1 0.976, kesinlik 0.984, duyarlılık 0.968; %10 bot yaygınlığında F1 0.921.

### Isolation Forest (denetimsiz, %10 yaygınlık, 20 tekrar)

- 12 seçili öznitelik: F1 0.153±0.022, ROC-AUC 0.743±0.031, PR-AUC 0.167
- 31 öznitelik: F1 0.354±0.041, ROC-AUC 0.838±0.011, PR-AUC 0.322

### Silhouette (NJW spektral gömme, bileşen başına, önceden sabitlenmiş protokol)

| Bileşen | Düğüm | Kenar | k | Silhouette |
|---|---|---|---|---|
| 0 | 449 | 983 | 18 | 0.125 |
| 304 | 930 | 17472 | 8 | 0.404 |

Düğüm-ağırlıklı ortalama: 0.313 (hedef >0,55 sağlanmadı).

## 2. TwiBot-20 (resmi train+dev → test; zaman terimi yok)

11,826 hesap, 903,397 kenar, 908 topluluk, Q=0.625.

| Öznitelik kümesi | #öz. | F1 | Kesinlik | Duyarlılık | ROC-AUC |
|---|---|---|---|---|---|
| Yalnızca profil (baz çizgi) | 12 | 0.844 | 0.754 | 0.958 | 0.865 |
| İçerik | 9 | 0.724 | 0.709 | 0.739 | 0.773 |
| Topolojik (graf) | 13 | 0.681 | 0.654 | 0.711 | 0.705 |
| İçerik + topolojik | 22 | 0.761 | 0.744 | 0.778 | 0.808 |
| Profil + içerik | 21 | 0.855 | 0.809 | 0.906 | 0.916 |
| Tümü (profil+içerik+graf) | 34 | 0.876 | 0.832 | 0.923 | 0.923 |

## 3. Ölçek testi

- Tweet düzeyi hat: 51,750 düğüm, 7,061,725 tweet: 45.1 sn.
- Tam yoğunlukta graf aşaması: 51,850 düğüm, 462,175 kenar: 7.7 sn.
- Üst sınır toplam: 50.7 sn (hedef <180 sn ✔).

## 4. Rus troll vaka çalışması (etiketsiz)

454 hesap, 203,461 tweet, 1,555 kenar, 214 izole hesap; 5 hücre (≥5 üye); Q=0.449; NJW Silhouette 0.516.

| Hücre | Üye | Yoğunluk | Skor | Öne çıkan hashtag'ler |
|---|---|---|---|---|
| 9 | 5 | 1.00 | 0.324 | merkelmussbleiben, merkel, g20 |
| 3 | 10 | 0.47 | 0.114 | debatenight, rncincle, debate |
| 1 | 48 | 0.39 | 0.089 | rejecteddebatetopics, betteralternativetodebates, thingsyoucantignore |
| 0 | 83 | 0.22 | 0.048 | maga, tcot, trump |
| 2 | 56 | 0.05 | 0.011 | nowplaying, blacklivesmatter, p2 |
