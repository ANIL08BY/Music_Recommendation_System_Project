# 🎵 Spotify Müzik Öneri Sistemi (Music Recommendation System)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-music-recommendation-system.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/Anl08By/Music_Recommendation_System_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/Music_Recommendation_System_Project)

Bu proje, Spotify kataloğundaki **81.343 tekil şarkının** akustik ses sinyalleri ve müzikal bağlam özelliklerini kullanarak çalışan içerik ve gizli faktör tabanlı uçtan uca bir **Müzik Öneri Sistemi** uygulamasıdır.

---

## 🔗 Canlı Bağlantılar

- 🚀 **Canlı Uygulama (Streamlit):** [https://anil-music-recommendation-system.streamlit.app/](https://anil-music-recommendation-system.streamlit.app/)
- 🤗 **Eğitilmiş Modeller ve Özellik Matrisleri (Hugging Face):** [https://huggingface.co/Anl08By/Music_Recommendation_System_Project/tree/main](https://huggingface.co/Anl08By/Music_Recommendation_System_Project/tree/main)
- 💻 **Kaynak Kodlar (GitHub):** [https://github.com/ANIL08BY/Music_Recommendation_System_Project](https://github.com/ANIL08BY/Music_Recommendation_System_Project)

---

## 🎯 Projenin Amacı ve Öneri Mimarisi

Kullanıcının sevdiği bir parçanın ritim, enerji, akustiklik ve duygu durumuna (*valence*) en yakın şarkıları anında keşfedebilmesi için dört katmanlı bir öneri mimarisi geliştirilmiştir:

1. **Akustik KNN Şarkı Radyosu (`NearestNeighbors`):** Ölçeklendirilmiş ses özellikleri uzayında **Kosinüs Mesafesi** hesaplayarak seçilen parçaya akustik dokusu en çok benzeyen şarkıları önerir.
2. **Gizli Akustik Uzay (`TruncatedSVD - 8 Bileşen`):** Çok boyutlu ses ve tür özelliklerini 8 bileşenli gizli temsil uzayına indirgeyerek temel müzikal karakteri örtüşen şarkıları yakalar.
3. **Küresel ve Tür Bazlı Popülerlik Sıralaması:** Yeni kullanıcılar (*cold-start*) için tüm katalogda veya seçilen müzik türünde (*genre*) en yüksek popülerliğe sahip hit parçaları listeler.
4. **Top 500 Akustik Profil Korelasyonu (`Pearson / corrwith`):** En popüler 500 hit şarkı arasında akustik sinyal profillerinin doğrusal korelasyonunu analiz eder.

---

## 🧪 Özellik Mühendisliği (Feature Engineering) ve Ön İşleme

- **Tekilleştirme (Deduplication):** Farklı albüm veya çalma listelerinde tekrar eden parçalar temizlenerek 81.343 benzersiz şarkı profili elde edilmiştir.
- **Uç Değer Baskılama (IQR Clipping):** `duration_ms`, `loudness`, `speechiness` ve `tempo` gibi çarpık dağılımlı değişkenlerdeki aşırı uç değerler IQR sınırlarıyla dengelenmiştir.
- **Türetilmiş Müzikal Bağlam Skorları:**
  - `party_score`: Dans edilebilirlik (`danceability`) ve enerji (`energy`) etkileşimini temsil eden parti/hareketlilik skoru.
  - `mood_energy`: Pozitif duygu durumu (`valence`) ile enerjinin birleşiminden oluşan mod göstergesi.
- **Ölçeklendirme:** Tüm sayısal akustik sinyaller `StandardScaler` ile aynı ölçeğe getirilerek uzaklık tabanlı algoritmaların büyük ölçekli değişkenlerden (`tempo`, `duration_ms`) yanlı etkilenmesi önlenmiştir.

---

## 📂 Proje Dosya Yapısı

```text
Music_Recommendation_System_Project/
├── app.py                              # Streamlit interaktif müzik öneri arayüzü
├── Music_Recommendation_System.ipynb   # EDA, özellik mühendisliği ve model eğitimi
├── requirements.txt                    # Gerekli Python kütüphaneleri
├── .gitignore                          # Git takip dışı dosya kuralları
└── README.md                           # Proje dokümantasyonu
```

### 🤗 Hugging Face Üzerinde Barındırılan Model Dosyaları
- `knn_music_model.joblib`: Kosinüs mesafesiyle eğitilmiş akustik KNN modeli
- `X_scaled_features.joblib`: Standartlaştırılmış şarkı özellik matrisi
- `X_svd_latent.joblib`: 8 bileşenli `TruncatedSVD` gizli temsil matrisi
- `popularity_ranking.joblib`: Küresel popülerlik sıralama tablosu
- `music_feature_matrix.pkl`: Top 500 şarkı akustik korelasyon matrisi
- `tracks_metadata.pkl`: Şarkı adı, sanatçı, tür ve türetilmiş skorları içeren meta veri tablosu

---

## ⚙️ Yerel Kurulum ve Çalıştırma

Projeyi bilgisayarınızda çalıştırmak için:

```bash
# 1. Repoyu klonlayın
git clone https://github.com/ANIL08BY/Music_Recommendation_System_Project.git
cd Music_Recommendation_System_Project

# 2. Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt

# 3. Streamlit uygulamasını çalıştırın
streamlit run app.py
```

---

## 🧰 Kullanılan Teknolojiler

- **Dil:** Python 3.12+
- **Makine Öğrenmesi:** `scikit-learn` (`NearestNeighbors`, `TruncatedSVD`, `StandardScaler`, `cosine_similarity`)
- **Veri İşleme:** `pandas`, `numpy`, `scipy`
- **Dağıtım ve Arayüz:** `streamlit`, `huggingface-hub`, `joblib`