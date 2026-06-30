# NMF Tabanlı Film Öneri Sistemi

MovieLens 1M veri seti üzerinde Non-Negative Matrix Factorization (NMF) ve içerik tabanlı filtrelemeyi birleştiren hibrit bir film öneri sistemi. Streamlit arayüzü ile kullanıcı bazlı öneri yapılabilir.

## Nasıl Çalışır

**Collaborative Filtering (NMF):** Kullanıcı-film derecelendirme matrisi W (kullanıcı) ve H (film) latent faktör matrislerine ayrıştırılır. Tahmin edilen puan W·H çarpımıyla elde edilir.

**Content-Based Filtering:** Film türleri (genre) multi-hot encoding ile vektöre dönüştürülür. Kullanıcının izlediği filmlere cosine benzerliğiyle ağırlıklandırılmış puan tahmini yapılır.

**Hibrit Skor:** `α × CF + (1-α) × CB`

α değeri kullanıcının rating sayısına göre dinamik olarak ayarlanır. Az rating'i olan cold-start kullanıcılarda içerik tabanlı ağırlık artar, warm kullanıcılarda CF baskın gelir.

**Eksik Değer Stratejisi:** Sıfır doldurma yerine item mean imputation kullanılır — her filmin eksik değeri o filmin ortalama puanıyla doldurulur.

## Veri Seti

[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) — 6.040 kullanıcı, ~3.900 film, 1.000.209 derecelendirme.

`NMF/ml-1m/` klasörüne üç dosya gelmesi gerekir: `movies.dat`, `ratings.dat`, `users.dat`.

## Kurulum

```bash
git clone https://github.com/akatakan/Non-Negative-Matrix---Recommender.git
cd Non-Negative-Matrix---Recommender/NMF

uv sync
```

## Kullanım

**Streamlit arayüzü:**
```bash
uv run streamlit run app.py
```

**Komut satırı:**
```bash
uv run python main.py
```

`main.py` içindeki `test_n_component` satırını aktif edersen farklı bileşen sayılarının RMSE'ye etkisini grafik olarak görebilirsin.

## Proje Yapısı

```
NMF/
├── ml-1m/              # MovieLens 1M veri seti
├── utils/
│   ├── util.py         # .dat dosyası okuyucu
│   └── content.py      # Genre matrisi, benzerlik, CB skor, hibrit öneri
├── main.py             # Komut satırı pipeline
├── app.py              # Streamlit arayüzü
└── pyproject.toml
```

## Atıf

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems*, 5(4). DOI: [10.1145/2827872](http://dx.doi.org/10.1145/2827872)
