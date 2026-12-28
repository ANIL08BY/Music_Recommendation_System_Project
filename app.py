import joblib
import numpy as np
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download
from sklearn.metrics.pairwise import cosine_similarity

# Sayfa yapılandırması
st.set_page_config(
    page_title="Müzik Öneri Sistemi",
    page_icon="🎵",
    layout="wide"
)

REPO_ID = "Anl08By/Music_Recommendation_System_Project"
SUBFOLDER = "saved_models_music"


def hf_dosya_indir(dosya_adi):
    """Dosyayı Hugging Face ana dizininden veya alt klasörden indirir."""
    try:
        return hf_hub_download(repo_id=REPO_ID, filename=dosya_adi)
    except Exception:
        return hf_hub_download(repo_id=REPO_ID, filename=f"{SUBFOLDER}/{dosya_adi}")


@st.cache_resource(show_spinner="Spotify akustik modelleri Hugging Face üzerinden yükleniyor...")
def modelleri_yukle():
    knn_model = joblib.load(hf_dosya_indir("knn_music_model.joblib"))
    X_scaled = joblib.load(hf_dosya_indir("X_scaled_features.joblib"))
    X_svd = joblib.load(hf_dosya_indir("X_svd_latent.joblib"))
    pm = joblib.load(hf_dosya_indir("popularity_ranking.joblib"))
    mf = pd.read_pickle(hf_dosya_indir("music_feature_matrix.pkl"))
    df_meta = pd.read_pickle(hf_dosya_indir("tracks_metadata.pkl"))
    return knn_model, X_scaled, X_svd, pm, mf, df_meta


st.title("🎵 Spotify Müzik Öneri Sistemi (Music Recommendation System)")
st.markdown(
    "81.343 tekil şarkının akustik sinyalleri ve türetilmiş bağlam skorları (`party_score`, `mood_energy`) "
    "kullanılarak eğitilen **Popülerlik**, **KNN (Kosinüs)** ve **TruncatedSVD / Profil Korelasyonu** "
    "tabanlı müzik tavsiye sistemi."
)

knn_model, X_scaled, X_svd, pm, mf, df_meta = modelleri_yukle()

st.sidebar.header("⚙️ Öneri ve Filtre Ayarları")
oneri_sayisi = st.sidebar.slider("Önerilecek Şarkı Sayısı", min_value=5, max_value=20, value=5)

turler = ["Tümü"] + sorted(df_meta["track_genre"].unique().tolist())
secilen_tur = st.sidebar.selectbox("Müzik Türü Filtresi (İsteğe Bağlı):", turler)
tum_katalog = st.sidebar.checkbox("Tüm Kataloğu Listele (81.343 Şarkı)", value=False)

if secilen_tur != "Tümü":
    aday_df = df_meta[df_meta["track_genre"] == secilen_tur]
else:
    aday_df = df_meta if tum_katalog else df_meta.head(5000)

tab1, tab2, tab3 = st.tabs([
    "🎧 Akustik Şarkı Radyosu (KNN & SVD)",
    "🔥 En Popüler Hit Şarkılar",
    "🎼 Akustik Profil Korelasyonu (Top 500)"
])

with tab1:
    st.subheader("Seçilen Şarkıya Göre Akustik Olarak En Benzer Şarkılar")
    secenekler = aday_df["track_artist"].tolist()
    secilen_etiket = st.selectbox("Referans bir şarkı seçin:", secenekler, index=0)

    sarki_idx = aday_df[aday_df["track_artist"] == secilen_etiket].index[0]
    secilen_satir = df_meta.loc[sarki_idx]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tür (Genre)", secilen_satir["track_genre"])
    m2.metric("Popülerlik", int(secilen_satir["popularity"]))
    m3.metric("Parti Skoru", f"{secilen_satir['party_score']:.2f}")
    m4.metric("Pozitif Enerji", f"{secilen_satir['mood_energy']:.2f}")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📌 KNN (NearestNeighbors - Kosinüs)")
        n_komsu = min(oneri_sayisi + 1, len(X_scaled))
        mesafeler, indeksler = knn_model.kneighbors([X_scaled[sarki_idx]], n_neighbors=n_komsu)
        onerilen_idx = indeksler[0][1:]

        knn_sonuc = df_meta.iloc[onerilen_idx][
            ["track_name", "artists", "track_genre", "popularity"]
        ].copy()
        knn_sonuc["Benzerlik Skoru"] = np.round(1 - mesafeler[0][1:], 4)
        knn_sonuc.columns = ["Şarkı Adı", "Sanatçı", "Tür", "Popülerlik", "Benzerlik Skoru"]
        st.dataframe(knn_sonuc, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("#### 🧠 Matrix Factorization (8 Bileşenli SVD)")
        benzerlikler = cosine_similarity([X_svd[sarki_idx]], X_svd)[0]
        svd_idx = np.argsort(benzerlikler)[::-1][1 : oneri_sayisi + 1]

        svd_sonuc = df_meta.iloc[svd_idx][
            ["track_name", "artists", "track_genre", "popularity"]
        ].copy()
        svd_sonuc["SVD Benzerliği"] = np.round(benzerlikler[svd_idx], 4)
        svd_sonuc.columns = ["Şarkı Adı", "Sanatçı", "Tür", "Popülerlik", "SVD Benzerliği"]
        st.dataframe(svd_sonuc, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Küresel Popülerlik Sıralaması (Cold-Start Önerileri)")
    top_n = st.slider("Listelenecek Hit Şarkı Sayısı", min_value=5, max_value=50, value=15)

    if secilen_tur == "Tümü":
        pop_tablo = pm.sort_values(by="rank", ascending=True).head(top_n).reset_index()
        pop_tablo.columns = [
            "Şarkı Adı", "Sanatçı", "Kayıt Sayısı", "Toplam Popülerlik",
            "Popülerlik Puanı", "Popülerlik Payı (%)", "Sıra"
        ]
        pop_tablo = pop_tablo[["Sıra", "Şarkı Adı", "Sanatçı", "Popülerlik Puanı", "Popülerlik Payı (%)"]]
        pop_tablo["Sıra"] = pop_tablo["Sıra"].astype(int)
        pop_tablo["Popülerlik Payı (%)"] = pop_tablo["Popülerlik Payı (%)"].round(5)
    else:
        pop_tablo = (
            df_meta[df_meta["track_genre"] == secilen_tur]
            .sort_values("popularity", ascending=False)
            .head(top_n)[["track_name", "artists", "track_genre", "popularity", "party_score", "mood_energy"]]
            .copy()
        )
        pop_tablo.columns = ["Şarkı Adı", "Sanatçı", "Tür", "Popülerlik", "Parti Skoru", "Pozitif Enerji"]
        pop_tablo["Parti Skoru"] = pop_tablo["Parti Skoru"].round(2)
        pop_tablo["Pozitif Enerji"] = pop_tablo["Pozitif Enerji"].round(2)

    st.dataframe(pop_tablo, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("En Popüler 500 Şarkı Arasında Akustik Korelasyon (corrwith)")
    pop_500_listesi = list(mf.columns)
    secilen_500 = st.selectbox("Top 500 listesinden şarkı seçin:", pop_500_listesi, index=0)

    korelasyon = mf.corrwith(mf[secilen_500]).dropna()
    korelasyon = korelasyon.drop(labels=[secilen_500], errors="ignore").sort_values(ascending=False)

    kor_df = pd.DataFrame({
        "Şarkı - Sanatçı": korelasyon.head(oneri_sayisi).index,
        "Pearson Akustik Korelasyon": korelasyon.head(oneri_sayisi).values.round(4)
    })
    st.dataframe(kor_df, use_container_width=True, hide_index=True)
