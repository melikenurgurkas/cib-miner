# CIB-Miner

**Sosyal Ağlarda Graf Madenciliği ve Zamansal Davranış Analizi ile Koordineli Bot Ağlarının Tespiti**

Veri Madenciliği dersi bitirme projesi. Hesapları tek tek sınıflandırmak yerine, aynı içeriği kısa sürede paylaşan hesapların oluşturduğu koordineli hücreleri ağırlıklı bir graf üzerinde bulur.

Yazarlar: Melike Nur Gürkaş, Ahmet Emin Özdemir, Yaşar Gediz

## Boru hattı

1. Ön işleme (zaman damgası, hashtag/mention, metin temizleme)
2. Koordinasyon grafı (olay tablosu, eşzamanlı eylem çiftleri, kenar ağırlığı)
3. Öznitelik mühendisliği (31 öznitelik: 13 topolojik, 13 zamansal, 5 içerik; baz çizgi için 12 profil özniteliği)
4. Topluluk tespiti (Louvain, Infomap) ve sınıflandırma (LightGBM, Isolation Forest)
5. Açıklanabilirlik ve görselleştirme (SHAP, ısı haritası, alt-graf şekilleri)

Kenar ağırlığı: W_ij = α·Jaccard(H_i, H_j) + β·exp(−λ·Δt_ij), α = β = 0,5, λ = 1/30 sn⁻¹. H_u, hesabın paylaştığı içerik öğeleridir (retweet kaynağı, normalize metin özeti, hashtag); Δt_ij, iki hesabın aynı öğeyi 30 sn içinde paylaştığı eylemlerin ortalama zaman farkıdır. Bir kenar için en az 2 eşzamanlı eylem gerekir. Çift madenciliği vektörleştirilmiştir.

## Veri setleri

| Veri | Kullanım | Konum |
|---|---|---|
| Cresci-2017 (genuine_accounts, social_spambots_1) | Ana deney (zaman damgalı, etiketli) | data/cresci/ |
| TwiBot-20 (train/dev/test) | Genelleme (zaman damgası yok) | data/twibot/ |
| Russian Troll Tweets (Kaggle) | Etiketsiz vaka çalışması | data/tweets.csv |

Veri setleri boyutları nedeniyle depoya eklenmemiştir; ilgili klasörlere yerleştirilmelidir.

## Çalıştırma

    pip install -r requirements.txt
    ./run_all.sh

Betikler `scripts/` altında sırayla çalışır (01_prep_cresci, 02_run_cresci, 03_figures_cresci, 04_benchmark_scale, 05_twibot, 06_troll_case_study). Çıktılar `outputs/` klasörüne yazılır.

## Sonuçlar

| Hedef | Sonuç |
|---|---|
| F1 ≥ 0,88 | Cresci-2017: 0,976 (hold-out), 0,983 (5 katlı CV). TwiBot-20: 0,876 |
| Silhouette > 0,55 | Bot bileşeni 0,404, ağırlıklı ortalama 0,313; troll vaka çalışması 0,516 (hedefin altında) |
| Öznitelik uzayında %60 sadeleşme | 31 → 12 öznitelik (%61,3); F1 0,978 → 0,976 |
| 50 bin düğümde < 3 dk | 51.850 düğüm için üst sınır yaklaşık 51 sn (2 CPU) |

Ayrıntılar: `outputs/SONUCLAR.md`, ham değerler `outputs/*.json`, şekiller `outputs/figures/`.

## Sınırlılıklar

- Cresci-2017'de yalnızca profil özniteliklerini kullanan baz çizgi de F1 = 0,974 elde eder; graf ve zamansal özniteliklerin sınıflandırmaya katkısı küçüktür. Asıl katkı hücre yapısının ortaya çıkarılmasıdır (botların %93,8'i tek bileşende, 8 hücre).
- Cresci-2017'de gerçek ve bot hesap koleksiyonları farklı dönemlere aittir; mutlak sonuçlar iyimser olabilir.
- Denetimsiz Isolation Forest %10 bot yaygınlığında zayıftır (ROC-AUC 0,74–0,84; F1 0,15–0,35).
- Koordinasyon skoru hücre düzeyinde orta düzeyde ayrım sağlar (AUC 0,70, 23 topluluk).
- Graf etiketsiz ve tüm kullanıcılar üzerinde kurulur (transdüktif); eğitim/test ayrımı yalnızca model ve öznitelik seçimi içindir.
- Ölçek testi zaman kovası örneklemesi ve yaklaşık betweenness (cutoff = 8) kullanır; hız ölçümüdür, doğruluk iddiası taşımaz.
