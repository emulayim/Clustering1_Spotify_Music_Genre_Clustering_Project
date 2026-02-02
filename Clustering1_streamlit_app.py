import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import streamlit as st #webarayüzü
import pandas as pd #veri yapıları
import numpy as np #veri yapıları
import joblib #sklearn modelleri (scaler, kmeans)
import tensorflow as tf#Autoencoder encoder modeli
from tensorflow.keras.models import load_model
from sklearn.impute import SimpleImputer # Added for dynamic imputer creation

# Config (Uygulamanın:  başlığını ikonunu geniş ekran yerleşimini ayarlar.)
st.set_page_config(page_title="Spotify AI Segmentasyon", page_icon="🧠", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .metric-container {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 10px;
    }
    .stButton>button {
        width: 100%;
        background-color: #1DB954;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Function to create and fit the imputer
@st.cache_resource
def create_and_fit_imputer():
    df = pd.read_csv(os.path.join(BASE_DIR, "Spotify-2000.csv"), thousands=',')
    # These are the columns used in input_data, which are the features for the model
    numerical_cols = ['Beats Per Minute (BPM)', 'Energy', 'Danceability', 'Loudness (dB)',
                      'Liveness', 'Valence', 'Length (Duration)', 'Acousticness',
                      'Speechiness', 'Popularity']
    
    imputer = SimpleImputer(strategy='mean')
    imputer.fit(df[numerical_cols])
    return imputer

# 1. Modelleri Yükle
@st.cache_resource #Model ve scaler her kullanıcı etkileşiminde yeniden yüklenmez Performans ve stabilite sağlar
def load_artifacts():
    try:
        # Ön işleme araçları
        scaler = joblib.load(os.path.join(BASE_DIR, "scaler.joblib")) #Ölçekleme (distance-based şart)
        
        # Create and fit imputer dynamically
        imputer = create_and_fit_imputer()

        # Derin Öğrenme Modeli (Autoencoder - Encoder Part)
        encoder = load_model(os.path.join(BASE_DIR, "dl_encoder.h5"))#Feature extraction (latent space)
        
        # Kümeleme Modeli (Latent Space üzerinde eğitilmiş KMeans olmalı)
        kmeans = joblib.load(os.path.join(BASE_DIR, "kmeans_model.joblib")) #Küme ataması
        centroids = joblib.load(os.path.join(BASE_DIR, "centroids.joblib"))#Küme profili / yorumlama
        
        return encoder, kmeans, scaler, imputer, centroids
    except Exception as e:
        st.error(f"Error loading models or artifacts: {e}")
        return None, None, None, None, None

encoder, kmeans, scaler, imputer, centroids = load_artifacts()

if encoder is None or kmeans is None or scaler is None or imputer is None or centroids is None or centroids.empty:
    st.error("Modeller veya artifact'ler yüklenemedi! Lütfen 'Spotify-2000.csv' dosyasını ve model dosyalarını kontrol edin.")
    st.stop()

# 2. Başlık ve Açıklama
st.title("🧠 Spotify Derin Öğrenme Müzik Analizi")
st.markdown("Bu uygulama, **Autoencoder (Yapay Sinir Ağı)** kullanarak şarkının 'DNA'sını çıkarır ve KMeans ile hangi müzik karakterine ait olduğunu belirler.")

# 3. Sidebar - Kullanıcı Girişi
with st.sidebar:
    st.header("🎚️ Şarkı Mikseri")
    #Burada kullanıcıdan alınan değerler: ham, yorumlanabilir, ölçeklenmemiş, etiketsiz 
    #Bu değerler eğitim setindeki feature isimleriyle birebir eşleşir.
    bpm = st.slider("BPM (Tempo)", 50, 220, 125, help="Dakikadaki vuruş sayısı")
    energy = st.slider("Enerji", 0, 100, 80, help="Şarkının yoğunluğu ve aktivitesi")
    dance = st.slider("Dans Edilebilirlik", 0, 100, 75, help="Ritim ve düzenlilik")
    loudness = st.slider("Ses Yüksekliği (dB)", -60, 0, -5, help="Desibel cinsinden ortalama ses")
    valence = st.slider("Valence (Pozitiflik)", 0, 100, 60, help="Müzikal pozitiflik (Mutluluk)")
    length = st.number_input("Süre (Saniye)", 60, 600, 210)
    acoustic = st.slider("Akustiklik", 0, 100, 5)
    liveness = st.slider("Canlılık", 0, 100, 10)
    speech = st.slider("Konuşma Oranı", 0, 100, 5)
    pop = st.slider("Popülerlik", 0, 100, 50)

# Veriyi Hazırla
input_data = pd.DataFrame([{
    'Beats Per Minute (BPM)': bpm, 'Energy': energy, 'Danceability': dance,
    'Loudness (dB)': loudness, 'Liveness': liveness, 'Valence': valence,
    'Length (Duration)': length, 'Acousticness': acoustic,
    'Speechiness': speech, 'Popularity': pop
}])
#Model, kolon adlarına duyarlıdır.Feature order ve isim uyumu bozulmaz
# 4. Ana Ekran - Analiz
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("🎼 Girdi Analizi")
    st.dataframe(input_data, use_container_width=True)

    if st.button("Şarkıyı Analiz Et"):
        with st.spinner("Yapay Zeka Şarkıyı Dinliyor..."):
            # A. Ön İşleme
            X_imp = imputer.transform(input_data)
            X_sc = scaler.transform(X_imp)
            
            # B. Derin Öğrenme - Latent Space Gösterimi
            # Encoder ile veriyi 3 boyutlu gizli uzaya indirgiyoruz
            latent_vector = encoder.predict(X_sc)
            #Girdi (örneğin 10 feature) → Autoencoder encoder → 3 boyutlu soyut müzik temsili.
            #Bu vektör:daha yoğun, daha az gürültülü, clustering için daha uygundur
            # C. Küme Tahmini
            cluster_id = kmeans.predict(latent_vector)[0]
            
            # D. Yorumlama (Vibe)
            center = centroids.iloc[cluster_id]
            vibe = "Tanımsız"
            if center['Energy'] > 70 and center['Danceability'] > 65: vibe = "🔥 Party / Club"
            elif center['Acousticness'] > 60: vibe = "☕ Chill / Akustik"
            elif center['Energy'] > 80: vibe = "🎸 Rock / Workout"
            elif center['Valence'] > 70: vibe = "☀️ Happy / Pop"
            elif center['Valence'] < 30: vibe = "🌧️ Sad / Melankolik"
            else: vibe = "📻 Radyo / Dengeli"

            # Sonuçları Göster
            st.success(f"**Tespit Edilen Vibe:** {vibe}")
            
            # Latent Vector Görselleştirme
            st.info("🧠 **AI Bakış Açısı (Latent Space):** Autoencoder bu şarkıyı şu 3 gizli özellik ile tanımlıyor:")
            st.code(str(latent_vector[0]), language="python")

with col2:
    st.subheader("📊 Küme Profili")
    # Radar Chart için veri hazırlığı (Normalize edilmiş değerler)
    categories = ['Energy', 'Danceability', 'Valence', 'Acousticness', 'Liveness']
    
    # Input vs Cluster Center Comparison
    if 'cluster_id' in locals():
        # Basit bir bar chart ile karşılaştırma
        comparison_df = pd.DataFrame({
            'Özellik': categories,
            'Şarkınız': [energy, dance, valence, acoustic, liveness],
            'Küme Ortalaması': [center[c] for c in categories]
        }).set_index('Özellik')
        
        st.bar_chart(comparison_df)
    else:
        st.info("Analiz için butona basın.")