import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os
from datetime import datetime
import pandas as pd
import plotly.express as px

# ====================================================================
# --- Konfigurasi Halaman Utama & Tema ---
# ====================================================================
st.set_page_config(
    page_title="SkinAI | Analisis Kulit Cerdas",
    page_icon="✨",
    layout="wide"
)

# ====================================================================
# --- CSS Kustom untuk Desain "Futuristik Medis" ---
# ====================================================================
st.markdown("""
    <style>
    /* CSS untuk layout full-width */
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 1rem;
        padding-bottom: 1rem;
        max-width: 100% !important;
    }
    /* CSS untuk Card di Halaman Beranda */
    .card {
        background-color: #262730;
        border-radius: 10px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 8px 0 rgba(0,0,0,0.2);
        border: 1px solid #4D4D4D;
    }
    .card h2, .card h3 {
        color: #FFFFFF;
        margin-top: 0;
    }
    </style>
""", unsafe_allow_html=True)



# ====================================================================
# --- Pemuatan Model & Konfigurasi Awal ---
# ====================================================================
import gdown
import tempfile

@st.cache_resource
def load_keras_model():
    try:
        # ID FILE DRIVE (ganti dengan punyamu)
        file_id = "1nJZHuAJJJy8ppTbfuC3q1KbLXZKzmWe0"  # 🔁 GANTI ID ini
        
        # Lokasi sementara untuk simpan model
        temp_dir = tempfile.gettempdir()
        model_path = os.path.join(temp_dir, "best_xception_model.keras")
        
        # Kalau belum ada file model, download dulu dari Drive
        if not os.path.exists(model_path):
            st.sidebar.info("📥 Mengunduh model dari Google Drive...")
            url = f"https://drive.google.com/uc?id={file_id}"
            gdown.download(url, model_path, quiet=False)
        
        # Load model
        model = tf.keras.models.load_model(model_path)
        st.sidebar.success("✅ Model berhasil dimuat!")
        return model

    except Exception as e:
        st.sidebar.error(f"❌ Error memuat model: {e}")
        return None

# Load model
model = load_keras_model()

# Konfigurasi lain tetap
CLASS_NAMES = ['Acne', 'Carcinoma', 'Eczema', 'Keratosis', 'Milia', 'Rosacea']

IMG_SIZE = (299, 299)
HISTORY_DIR = "riwayat_deteksi_kulit"
os.makedirs(HISTORY_DIR, exist_ok=True)


# ====================================================================
# --- Database Teks untuk Edukasi ---
# ====================================================================
edukasi_penyakit = {
    "Carcinoma": {
        "deskripsi": "Jenis kanker kulit paling umum, sering muncul di area yang terpapar matahari. Deteksi dini sangat krusial.",
        "gejala": "- Benjolan seperti mutiara atau lilin.\n- Luka datar berwarna seperti daging atau coklat.\n- Borok yang tidak kunjung sembuh.",
        "saran": "Segera konsultasikan dengan dokter spesialis kulit (dermatologis). Perawatan mungkin melibatkan pembedahan, radiasi, atau krim topikal.",
    },
    "Keratosis": {
        "deskripsi": "Pertumbuhan kulit non-kanker. Actinic Keratosis dianggap prakanker, sementara Seborrheic Keratosis jinak.",
        "gejala": "- Bercak kasar dan bersisik (Actinic).\n- Benjolan seperti kutil berwarna coklat, hitam, atau terang (Seborrheic).",
        "saran": "Meskipun seringkali jinak, penting untuk diperiksa oleh dokter untuk menyingkirkan kemungkinan kanker kulit. Perawatan bisa meliputi cryotherapy (pembekuan) atau pengangkatan.",
    },
    "Acne": {
        "deskripsi": "Kondisi umum yang terjadi saat folikel rambut tersumbat oleh minyak dan sel kulit mati, menyebabkan jerawat.",
        "gejala": "- Komedo putih, komedo hitam.\n- Papula (benjolan kecil kemerahan).\n- Pustula (papula dengan nanah di ujungnya).\n- Nodul dan kista (benjolan besar di bawah kulit).",
        "saran": "Jaga kebersihan wajah, gunakan produk non-komedogenik. Untuk kasus parah, dermatologis dapat meresepkan retinoid topikal, antibiotik, atau perawatan lain.",
    },
    "Eczema": {
        "deskripsi": "Juga dikenal sebagai dermatitis atopik, kondisi ini menyebabkan kulit meradang, gatal, kering, dan pecah-pecah.",
        "gejala": "- Kulit kering dan sensitif.\n- Gatal hebat.\n- Bercak merah hingga coklat keabuan.\n- Benjolan kecil yang mungkin mengeluarkan cairan saat digaruk.",
        "saran": "Gunakan pelembap secara teratur, hindari pemicu seperti sabun keras atau alergen. Dokter mungkin meresepkan krim kortikosteroid untuk mengendalikan peradangan.",
    },
    "Rosacea": {
        "deskripsi": "Kondisi kulit kronis yang menyebabkan kemerahan persisten dan benjolan kecil berisi nanah di wajah.",
        "gejala": "- Kemerahan di bagian tengah wajah.\n- Pembuluh darah kecil yang terlihat di hidung dan pipi.\n- Benjolan merah atau pustula.\n- Mata iritasi dan bengkak (ocular rosacea).",
        "saran": "Identifikasi dan hindari pemicu (makanan pedas, alkohol, stres). Dokter dapat memberikan resep gel atau antibiotik oral untuk mengelola gejala.",
    },
    "Milia": {
        "deskripsi": "Milia adalah benjolan kecil berwarna putih atau kekuningan yang terbentuk ketika keratin (protein kulit) terperangkap di bawah permukaan kulit. Umumnya tidak berbahaya.",
        "gejala": "- Benjolan kecil, keras, dan bulat seperti biji pasir.\n- Biasanya tidak gatal atau nyeri.\n- Paling sering muncul di wajah, terutama di sekitar mata, hidung, dan pipi.",
        "saran": "Milia seringkali hilang dengan sendirinya. Hindari memencetnya. Untuk alasan kosmetik, dermatologis dapat menghilangkannya melalui prosedur ekstraksi, chemical peel, atau laser.",
    }
}

# ====================================================================
# --- Fungsi Prediksi ---
# ====================================================================
def predict_image(image, model):
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    img = image.resize(IMG_SIZE)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array)
    return predictions[0]

# ====================================================================
# --- Halaman Aplikasi ---
# ====================================================================
def home_page():
    st.markdown('<h1 class="page-header">🔬 Selamat Datang di SkinAI</h1>', unsafe_allow_html=True)
    st.subheader("Platform Analisis Kulit Cerdas Berbasis AI")

    # --- Penyesuaian Layout Gambar ---
    # Rasio diubah agar margin lebih besar dan gambar lebih kecil
    col1, col2 = st.columns([1, 2])
    with col1:
        try:
            img = Image.open("skin_ai_cover.jpg")
            st.image(img, caption="SkinAI", use_container_width=True)
        except FileNotFoundError:
            st.error("Gambar bgikan.jpg tidak ditemukan!")
    # ------------------ Misi ------------------
    st.markdown("""
        ### 🎯 Misi Kami
        SkinAI dirancang untuk memberikan wawasan awal mengenai kondisi kulit melalui teknologi AI canggih. 
        Aplikasi ini menganalisis gambar lesi kulit untuk memberikan klasifikasi yang cepat dan informatif. 
        Gunakan navigasi di samping untuk memulai.

        **Peringatan:** Aplikasi ini bukan pengganti diagnosis medis profesional. Selalu konsultasikan dengan dokter.
    """)

    # 🔻 Pemisah
    st.markdown('<div style="height:20px;"></div><hr style="border: 1px solid #2c2f44;"><div style="height:20px;"></div>', unsafe_allow_html=True)

    # ------------------ Cara Kerja ------------------
    st.markdown("### ⚙️ Cara Kerja Aplikasi")
    cols = st.columns(4)
    with cols[0]:
        st.markdown("#### 1. Unggah Gambar")
        st.markdown("Pilih gambar lesi kulit yang jelas dari perangkat Anda.")
    with cols[1]:
        st.markdown("#### 2. Analisis AI")
        st.markdown("Model AI kami akan memproses dan menganalisis gambar.")
    with cols[2]:
        st.markdown("#### 3. Lihat Hasil")
        st.markdown("Dapatkan hasil prediksi beserta tingkat keyakinan.")
    with cols[3]:
        st.markdown("#### 4. Pelajari")
        st.markdown("Gunakan ensiklopedia untuk info detail mengenai kondisi kulit.")

    # 🔻 Pemisah
    st.markdown('<div style="height:20px;"></div><hr style="border: 1px solid #2c2f44;"><div style="height:20px;"></div>', unsafe_allow_html=True)

    # ------------------ Sekilas Teknologi ------------------
    st.markdown("### 📊 Sekilas tentang Teknologi Kami")
    stat_col1, stat_col2, stat_col3 = st.columns(3)
    stat_col1.metric("Kelas Penyakit", len(CLASS_NAMES), "Jenis")
    stat_col2.metric("Arsitektur AI", "Xception", "CNN")
    stat_col3.metric("Ukuran Input Gambar", f"{IMG_SIZE[0]}px")


def detection_page():
    st.markdown('<h1 class="page-header">🔍 Pusat Analisis Kulit</h1>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_file = st.file_uploader("Unggah Gambar Lesi Kulit di Sini:", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            # Ganti ke use_container_width untuk menghilangkan peringatan
            st.image(image, caption="Gambar yang Diunggah", use_container_width=True)
       

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("💡 Tips Foto Akurat")
        st.markdown("""
        - **Cahaya Terang & Merata**
        - **Fokus Tajam & Jelas**
        - **Foto Jarak Dekat (Close-up)**
        - **Satu Lesi per Foto**
        """)
       

        if uploaded_file is not None:
            if st.button("🚀 Mulai Analisis Sekarang", use_container_width=True):
                if model is None:
                    st.error("Model tidak berhasil dimuat.")
                    return

                with st.spinner('AI sedang bekerja...'):
                    all_predictions = predict_image(image, model)
                    
                    if len(all_predictions) != len(CLASS_NAMES):
                         st.session_state['prediction_error'] = {
                             "model_outputs": len(all_predictions),
                             "defined_classes": len(CLASS_NAMES)
                         }
                    else:
                        pred_class_idx = np.argmax(all_predictions)
                        confidence = np.max(all_predictions)
                        label = CLASS_NAMES[pred_class_idx]
                        
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        save_path = os.path.join(HISTORY_DIR, f"{timestamp}_{label}.png")
                        image.save(save_path, "PNG")

                        st.session_state['last_prediction'] = {
                            'label': label,
                            'confidence': confidence,
                            'all_predictions': all_predictions
                        }
                        if 'prediction_error' in st.session_state:
                            del st.session_state['prediction_error']
                        
                st.rerun()

    if 'prediction_error' in st.session_state:
        error_info = st.session_state['prediction_error']
        st.error(f"**Kesalahan Konfigurasi Model**")
        st.warning(f"""
        Terjadi ketidakcocokan antara model AI dan konfigurasi aplikasi.
        - **Output Model:** Model menghasilkan {error_info['model_outputs']} kelas.
        - **Konfigurasi Aplikasi:** Anda mendefinisikan {error_info['defined_classes']} kelas dalam daftar `CLASS_NAMES`.
        
        **Cara Memperbaiki:** Harap perbarui daftar `CLASS_NAMES` di file `app.py` agar jumlah dan urutannya sama persis dengan kelas yang digunakan saat melatih model.
        """)


    if 'last_prediction' in st.session_state:
        st.markdown("---")
        st.markdown('<h2 class="page-header">📊 Hasil Analisis</h2>', unsafe_allow_html=True)
        
        res_col1, res_col2 = st.columns([1,1])
        
        pred = st.session_state['last_prediction']
        
        with res_col1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.metric("Hasil Prediksi", pred['label'])
            st.metric("Tingkat Keyakinan", f"{pred['confidence']*100:.2f}%")
            
            with st.expander("Lihat Detail & Saran Umum"):
                info = edukasi_penyakit.get(pred['label'], {})
                st.markdown(f"**Gejala Umum:**\n{info.get('gejala', 'N/A')}")
                st.markdown(f"**Saran Umum:** {info.get('saran', 'N/A')}")
           
        
        with res_col2:
            df = pd.DataFrame({
                'Penyakit': CLASS_NAMES,
                'Keyakinan': pred['all_predictions'] * 100
            }).sort_values(by='Keyakinan', ascending=True)

            fig = px.bar(df, x='Keyakinan', y='Penyakit', orientation='h', text=df['Keyakinan'].apply(lambda x: f'{x:.2f}%'))
            fig.update_layout(template='plotly_dark', xaxis_title="Keyakinan (%)", yaxis_title="", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            fig.update_traces(marker_color='#0d6efd')
            st.plotly_chart(fig, use_container_width=True)

def education_page():
    st.markdown('<h1 class="page-header">📚 Ensiklopedia Kulit</h1>', unsafe_allow_html=True)

    selected_disease = st.selectbox("Pilih Penyakit untuk dipelajari:", list(edukasi_penyakit.keys()))
    
    info = edukasi_penyakit[selected_disease]
    
    
    st.markdown(f"### {selected_disease}")
    st.markdown(f"**Deskripsi:**\n\n{info.get('deskripsi', 'Informasi tidak tersedia.')}")
    st.markdown(f"**Gejala Umum:**\n\n{info.get('gejala', 'Informasi tidak tersedia.')}")
    st.markdown(f"**Saran Umum (Bukan Medis):**\n\n{info.get('saran', 'Informasi tidak tersedia.')}")
   

def history_page():
    st.markdown('<h1 class="page-header">📝 Riwayat Analisis</h1>', unsafe_allow_html=True)

    try:
        files = sorted([f for f in os.listdir(HISTORY_DIR) if f.endswith('.png')], reverse=True)
    except FileNotFoundError:
        files = []

    if not files:
        st.info("Anda belum memiliki riwayat analisis.")
    else:
        JUMLAH_KOLOM = 4
        cols = st.columns(JUMLAH_KOLOM)

        for i, file_name in enumerate(files):
            with cols[i % JUMLAH_KOLOM]:
                try:
                    parts = file_name.split('_')
                    # Format baru: YYYYMMDD_HHMMSS_Label.png
                    label = os.path.splitext(parts[2])[0] 
                    dt_object = datetime.strptime(f"{parts[0]}_{parts[1]}", "%Y%m%d_%H%M%S")
                    formatted_time = dt_object.strftime("%d %b %Y, %H:%M")
                except:
                    label, formatted_time = "N/A", "N/A"

                image_path = os.path.join(HISTORY_DIR, file_name)
                
                with st.container():
                   
                    st.image(image_path, use_container_width=True)
                    st.markdown(f"**Hasil:** `{label}`")
                    st.caption(f"{formatted_time}")
                    if st.button("Hapus", key=file_name, use_container_width=True):
                        os.remove(image_path)
                        st.rerun()
                    st.markdown('</div>', unsafe_allow_html=True)
                    
def about_page():
    st.markdown('<h1 class="page-header">ℹ️ Tentang SkinAI</h1>', unsafe_allow_html=True)
    
    st.markdown("""
        Aplikasi **SkinAI** adalah sebuah proyek demonstrasi yang memanfaatkan kekuatan *deep learning* untuk klasifikasi gambar penyakit kulit.
        - **Model AI**: Arsitektur **Xception** yang telah dilatih secara khusus.
        - **Framework**: Antarmuka pengguna dibangun dengan **Streamlit**.
        - **Visualisasi**: Grafik interaktif ditenagai oleh **Plotly Express**.
        
        Tujuan utama aplikasi ini adalah untuk edukasi dan memberikan wawasan awal. **Ini bukan alat diagnosis medis.**
    """)
    st.markdown('</div>', unsafe_allow_html=True)
    
# ====================================================================
# --- Sidebar & Navigasi Utama ---
# ====================================================================
st.sidebar.title("🧭 MENU NAVIGASI")
page_options = {
    "🏠 Beranda": home_page,
    "🔍 Analisis Kulit": detection_page,
    "📚 Ensiklopedia": education_page,
    "📝 Riwayat": history_page,
    "ℹ️ Tentang": about_page
}

selected_page = st.sidebar.radio("Pilih Halaman:", list(page_options.keys()))
page_options[selected_page]()

st.sidebar.markdown("---")
st.sidebar.info("© 2025 SkinAI | All Rights Reserved")