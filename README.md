# CIB-Miner — Koordineli Bot Ağlarının Graf Madenciliği ve Zamansal Davranış Analizi ile Tespiti

Veri Madenciliği dersi projesi (PRD v1.0, 5 Ekim 2026). Tekil hesap sınıflandırması yerine, **eş zamanlı aynı içeriği paylaşan hesapların oluşturduğu koordineli hücreleri** ağırlıklı graf üzerinde bulur.

```
Ham tweet verisi → 1. Ön işleme → 2. Koordinasyon grafı → 3. Öznitelik madenciliği
 → 4. Louvain/Infomap + LightGBM/Isolation Forest → 5. SHAP + ısı haritası + alt-graf görselleri
```

## Yöntem (kısa)
- **Kenar ağırlığı (PRD Aşama 2):** `W_ij = α·Jaccard(H_i,H_j) + β·exp(−λ·Δt_ij)`, α=β=0,5, λ=1/30 sn⁻¹.
  `H_u` = hesabın paylaştığı içerik öğeleri (retweet kaynağı, normalize metin özeti, hashtag). `Δt_ij` = iki hesabın **aynı öğeyi ≤30 sn içinde** paylaştığı eylemlerin ortalama zaman farkı. Kenar için en az 2 eşzamanlı eylem gerekir. Tüm tarama vektörleştirilmiştir (O(n²) çift taraması yok).
- **Öznitelikler (31):** 13 topolojik (PageRank, derece, arasallık, kümelenme katsayısı, k-core, topluluk yoğunluğu…), 13 zamansal (eylemler arası süre varyansı/entropisi, burstiness, saat entropisi, eşzamanlı eylem oranı…), 5 içerik (TF-IDF kosinüs örtüşmesi, tekrar eden metin…). Baz çizgi için 12 profil özniteliği ayrı tutulur.
- **Topluluk:** Louvain (bağlantılı bileşen bazında) ve Infomap. **Koordinasyon skoru:** yoğunluk × ortalama kenar ağırlığı × zamansal sıkılık.
- **Sınıflandırma:** LightGBM (etiketli veri), Isolation Forest (denetimsiz). **XAI:** SHAP.

## Veri setleri
| Veri | Kullanım | Konum |
|---|---|---|
| Cresci-2017 (genuine_accounts + social_spambots_1) | Ana deney (zaman damgalı, etiketli) | `data/cresci/cresci-2017.csv/datasets_full.csv/...` |
| TwiBot-20 (train/dev/test.json) | Genelleme (zaman damgası yok) | `data/twibot/` |
| Russian Troll Tweets (Kaggle) | Etiketsiz vaka çalışması | `data/tweets.csv` |

Veriler repoya eklenmez (`.gitignore`). `pip install -r requirements.txt && ./run_all.sh`

## Sonuçlar ve PRD hedefleri
| Hedef (PRD) | Sonuç | Durum |
|---|---|---|
| F1 ≥ 0,88 | Cresci-2017: **0,976** (hold-out) / **0,983** (5-kat CV). TwiBot-20: **0,876** | Cresci ✔ · TwiBot-20 ✘ (0,004 eksik) |
| Silhouette > 0,55 | Cresci bot ağı hücreleri: **0,40** (bileşen-ağırlıklı ort. 0,31) · troll vaka çalışması: **0,52** | ✘ |
| Öznitelik uzayı %60 sadeleşme | 31 → 12 öznitelik (**%61,3**); F1 0,978 → 0,976 | ✔ |
| 50 bin düğüm < 3 dk | 51.850 düğüm / 462 bin kenar: üst sınır **≈51 sn** (2 CPU) | ✔ |

Ayrıntılar: `outputs/SONUCLAR.md`, ham değerler `outputs/*.json`, şekiller `outputs/figures/`.

## Dürüstlük notları (rapora taşınmalı)
1. Cresci-2017'de **yalnızca profil kullanan baz çizgi de F1=0,974** alıyor; spambot-1 sınıflandırma açısından kolay. Graf/zamansal özniteliklerin katkısı burada küçük (0,974 → 0,978); asıl katkı **hücre yapısını** ortaya çıkarmak (930 botun tek bileşende toplanması, 8 hücre). TwiBot-20'de graf+içerik katkısı daha belirgin (profil+içerik 0,855 → tümü 0,876; AUC 0,916 → 0,923).
2. Cresci'de gerçek ve bot koleksiyonları **farklı dönemlerden**; gerçek–bot kenarı neredeyse hiç oluşmaz (4 kenar). Mutlak sonuçlar iyimser olabilir.
3. Isolation Forest (denetimsiz), %10 bot yaygınlığında zayıf: ROC-AUC 0,74–0,84, F1 0,15–0,35. Denetimli LightGBM aynı yaygınlıkta F1 ≈ 0,92.
4. Koordinasyon skoru hücre düzeyinde yalnızca orta ayrım sağlıyor (AUC 0,70, 23 topluluk); gerçek hesaplar da hashtag tesadüfleriyle kenar üretiyor.
5. Grafı etiketsiz ve tüm kullanıcılar üzerinde kuruyoruz (transdüktif); sınıflandırıcı train/test ayrımı yalnızca model ve öznitelik seçimi içindir.
6. Ölçek testi: örnekleme zaman kovalarıyla yapıldı, betweenness `cutoff=8` ile yaklaşıktır; hız ölçer, doğruluk iddiası taşımaz.
