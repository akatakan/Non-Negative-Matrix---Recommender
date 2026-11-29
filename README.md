# NMF tabanlı film öneri sistemi

Komut satırı ve yeni öneri modülü MovieLens 1M üzerinde yalnızca gözlenen puanların kare hatasını ve L2 cezasını en aza indiren negatif olmayan matris faktörizasyonu kullanılır. Eğitim, gözlenen kayıtlar üzerinde koordinat inişiyle yapılır.

Her aday için başlangıç puanı, 20 genel ortalama puanıyla dengelenmiş film ortalamasıdır. Tür tercihleri ve kullanıcının nötr puandan (3) sapmaları içerik skorunu belirler. NMF ve içerik skorları 1–5 aralığındadır. NMF faktörü olan filmlerde işbirlikçi ağırlık n/(n+k) olarak hesaplanır. Burada n, kullanıcının faktörü öğrenilmiş filmlere verdiği puan sayısıdır. k varsayılan olarak 10'dur.

Yeni kullanıcılar tür seçebilir ve filmleri puanlayabilir. Tercih girilmemişse ilk liste farklı birincil türlerden yüksek skorlu filmlerle başlar. Yeni puanlar öneri fonksiyonuna film kimliği ve puan eşlemesi olarak verilir. Henüz puan almamış filmler içerik skoruyla sıralamaya katılır.

Model modülü `NMF/utils/recommender.py` içinde bulunur. `load_data()` katalog ve puanları, `train(ratings)` eğitilmiş modeli, `recommend(movies, ratings, model, user_id=None, feedback=None, genres=(), n=10, k=10)` sıralanmış filmleri ve CF ağırlığını döndürür. Streamlit entegrasyonu ayrı yürütülmektedir.

## Çalıştırma

```bash
cd NMF
uv sync
uv run streamlit run app.py
uv run python main.py --user 67
```

Komut satırında veri setinde bulunmayan bir kullanıcı numarası yeni kullanıcı akışını çalıştırır. İsteğe bağlı olarak örneğin `--genre Comedy` kullanılabilir.

## Veri

Depodaki MovieLens 1M verisi ve kullanım koşulları için [veri setinin README dosyasına](NMF/ml-1m/README) bakın.

F. Maxwell Harper ve Joseph A. Konstan (2015). The MovieLens Datasets: History and Context. DOI 10.1145/2827872.

