import streamlit as st
import joblib
import re
import warnings
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings('ignore')

# Konfigurasi Halaman (Aesthetics & Premium feel)
st.set_page_config(page_title="Dashboard Sentimen Pupuk", page_icon="🌱", layout="wide")

# Custom CSS agar tampilan lebih menarik
st.markdown("""
<style>
    .stTextArea textarea {
        font-size: 16px !important;
        border-radius: 8px !important;
    }
    .stButton>button {
        width: 100%;
        background-color: #2e7d32;
        color: white;
        font-size: 18px;
        font-weight: bold;
        border-radius: 8px;
        padding: 10px;
        border: none;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #1b5e20;
        box-shadow: 0px 4px 10px rgba(0,0,0,0.2);
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0px 4px 6px rgba(0,0,0,0.1);
        background-color: white;
    }
    .result-title {
        font-size: 14px;
        color: #666;
        margin-bottom: 5px;
    }
    .info-card {
        padding: 18px 15px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0px 4px 6px rgba(0,0,0,0.1);
        background-color: white;
        height: 140px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        margin-bottom: 10px;
    }
    .batch-table {
        border-radius: 10px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

# 1. Fungsi Pre-processing yang sama dengan training
stopwords_id = ['yang', 'di', 'untuk', 'dengan', 'nya', 'dan', 'ini', 'itu', 'ke', 'dari', 'pada']

def clean_text(text):
    text = text.lower() # Case folding
    text = re.sub(r'@[A-Za-z0-9_]+', '', text) # Hapus mentions
    text = re.sub(r'https?://[A-Za-z0-9./]+', '', text) # Hapus URL
    text = re.sub(r'[^a-z\s]', '', text) # Hapus emoji, angka, dan tanda baca
    text = re.sub(r'\s+', ' ', text).strip() # Hapus spasi berlebih
    return text

def remove_stopwords(text):
    return ' '.join([word for word in text.split() if word not in stopwords_id])

# 2. Fungsi untuk load model dengan st.cache_resource agar tidak di-load ulang setiap interaksi
@st.cache_resource
def load_models():
    try:
        vec_bow = joblib.load('vectorizer_bow.pkl')
        model_bow = joblib.load('model_dt_bow.pkl')
        
        vec_ngram = joblib.load('vectorizer_ngram.pkl')
        model_ngram = joblib.load('model_dt_ngram.pkl')
        
        vec_tfidf = joblib.load('vectorizer_tfidf.pkl')
        model_tfidf = joblib.load('model_dt_tfidf.pkl')
        return vec_bow, model_bow, vec_ngram, model_ngram, vec_tfidf, model_tfidf
    except Exception as e:
        return None

models = load_models()

# ================= UI DASHBOARD =================

st.title("🌱 Dashboard Analisis Sentimen Pupuk")
st.markdown("Aplikasi web ini menggunakan model **Decision Tree** untuk menganalisis sentimen dari komentar masyarakat terhadap pupuk bersubsidi.")
st.markdown("---")

# ----------------- INFORMASI DATA & MODEL -----------------
st.markdown("### 📊 Informasi Model & Data")

# Mengambil total data dari kedua CSV
try:
    df_labeled = pd.read_csv('ig_comments_labeled.csv')
    total_labeled = len(df_labeled)
except:
    df_labeled = None
    total_labeled = 2014

try:
    df_merged = pd.read_csv('merged_comments.csv')
    total_merged = len(df_merged)
    total_ig = len(df_merged[df_merged['source'] == 'instagram'])
    total_tiktok = len(df_merged[df_merged['source'] == 'tiktok'])
except:
    df_merged = None
    total_merged = 8149
    total_ig = 2014
    total_tiktok = 6135

# Baris pertama: 4 kartu info
col_m1, col_m2, col_m3, col_m4 = st.columns(4)

with col_m1:
    st.markdown(f"""
        <div class="info-card" style="border-top: 5px solid #1565C0;">
            <div class="result-title" style="font-size: 14px; font-weight: bold;">📦 Total Instance</div>
            <h2 style="color: #1565C0; margin-bottom: 0px; font-size: 36px; line-height: 1.2;">{total_merged:,}</h2>
            <div style="font-size: 13px; color: #7f8c8d; margin-top: 4px;">merged_comments.csv</div>
        </div>
    """, unsafe_allow_html=True)

with col_m2:
    st.markdown(f"""
        <div class="info-card" style="border-top: 5px solid #E91E63;">
            <div class="result-title" style="font-size: 14px; font-weight: bold;">📸 Instagram</div>
            <h2 style="color: #E91E63; margin-bottom: 0px; font-size: 36px; line-height: 1.2;">{total_ig:,}</h2>
            <div style="font-size: 13px; color: #7f8c8d; margin-top: 4px;">Komentar</div>
        </div>
    """, unsafe_allow_html=True)

with col_m3:
    st.markdown(f"""
        <div class="info-card" style="border-top: 5px solid #000000;">
            <div class="result-title" style="font-size: 14px; font-weight: bold;">🎵 TikTok</div>
            <h2 style="color: #000000; margin-bottom: 0px; font-size: 36px; line-height: 1.2;">{total_tiktok:,}</h2>
            <div style="font-size: 13px; color: #7f8c8d; margin-top: 4px;">Komentar</div>
        </div>
    """, unsafe_allow_html=True)


st.markdown("<br>", unsafe_allow_html=True)

# Baris kedua: Chart akurasi
acc_data = pd.DataFrame({
    "Model Ekstraksi": ["Bag of Words", "N-Grams", "TF-IDF"],
    "Akurasi (%)": [81.89, 82.13, 80.65]
})

fig = px.bar(acc_data, x="Akurasi (%)", y="Model Ekstraksi", orientation='h', 
             color="Model Ekstraksi", 
             color_discrete_sequence=["#4CAF50", "#2196F3", "#FFC107"],
             text="Akurasi (%)")

fig.update_traces(
    texttemplate='<b>%{text}%</b>', 
    textposition='inside', 
    insidetextfont=dict(color='white', size=16),
    marker_line_width=0
)
fig.update_layout(
    title=dict(text="Akurasi Model Decision Tree", font=dict(size=16, color="#444"), x=0),
    showlegend=False,
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=0, r=20, t=35, b=0),
    xaxis=dict(showgrid=False, zeroline=False, visible=False, range=[0, 100]),
    yaxis=dict(title=None, showgrid=False, tickfont=dict(size=15, color="#444")),
    height=170
)

st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

st.markdown("---")

if models is None:
    st.error("⚠️ **Gagal memuat model!** Pastikan file `.pkl` sudah ada di direktori yang sama dengan menjalankan `python nlp_final.py` terlebih dahulu.")
else:
    vec_bow, model_bow, vec_ngram, model_ngram, vec_tfidf, model_tfidf = models

    # Input Komentar
    st.markdown("### 💬 Masukkan Komentar")
    user_input = st.text_area("Ketik teks di bawah ini untuk dianalisis:", height=120, placeholder="Contoh: Alhamdulillah kebijakan pupuk memihak ke petani...")

    # Tombol Prediksi
    if st.button("🚀 Prediksi Sentimen"):
        if user_input.strip() == "":
            st.warning("⚠️ Silakan masukkan teks komentar terlebih dahulu!")
        else:
            with st.spinner("⏳ Sedang menganalisis teks..."):
                # Pre-processing
                cleaned = clean_text(user_input)
                final_text = remove_stopwords(cleaned)
                
                # Ekstraksi fitur
                feat_bow = vec_bow.transform([final_text])
                feat_ngram = vec_ngram.transform([final_text])
                feat_tfidf = vec_tfidf.transform([final_text])
                
                # Melakukan prediksi
                pred_bow = model_bow.predict(feat_bow)[0]
                pred_ngram = model_ngram.predict(feat_ngram)[0]
                pred_tfidf = model_tfidf.predict(feat_tfidf)[0]

                # Mendapatkan probabilitas
                prob_bow = model_bow.predict_proba(feat_bow)[0]
                prob_ngram = model_ngram.predict_proba(feat_ngram)[0]
                prob_tfidf = model_tfidf.predict_proba(feat_tfidf)[0]
                
                # Mapping probabilitas ke label kelas
                prob_dict_bow = dict(zip(model_bow.classes_, prob_bow))
                prob_dict_ngram = dict(zip(model_ngram.classes_, prob_ngram))
                prob_dict_tfidf = dict(zip(model_tfidf.classes_, prob_tfidf))

                st.success("Analisis selesai!")
                
                # Fungsi untuk mengatur warna & simbol teks
                def get_result_ui(pred, prob_dict):
                    conf = prob_dict.get(pred, 0) * 100
                    if pred.lower() == 'positif':
                        return "🟢", "POSITIF", "#e8f5e9", "#2e7d32", conf
                    elif pred.lower() == 'negatif':
                        return "🔴", "NEGATIF", "#ffebee", "#c62828", conf
                    else:
                        return "⚪", "NETRAL", "#f5f5f5", "#424242", conf
                        
                sym_bow, txt_bow, bg_bow, c_bow, conf_bow = get_result_ui(pred_bow, prob_dict_bow)
                sym_ngr, txt_ngr, bg_ngr, c_ngr, conf_ngr = get_result_ui(pred_ngram, prob_dict_ngram)
                sym_tfi, txt_tfi, bg_tfi, c_tfi, conf_tfi = get_result_ui(pred_tfidf, prob_dict_tfidf)

                # Menampilkan 3 Kolom
                st.markdown("### 📊 Hasil Prediksi Ketiga Model")
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.markdown(f"""
                        <div class="result-box" style="border-top: 5px solid {c_bow};">
                            <div class="result-title">Decision Tree + Bag of Words</div>
                            <h3 style="color: {c_bow}; margin-bottom: 0px;">{sym_bow} {txt_bow}</h3>
                            <div style="font-size: 13px; color: #7f8c8d; margin-top: 5px;">Confidence: <b>{conf_bow:.1f}%</b></div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                with col2:
                    st.markdown(f"""
                        <div class="result-box" style="border-top: 5px solid {c_ngr};">
                            <div class="result-title">Decision Tree + N-Grams</div>
                            <h3 style="color: {c_ngr}; margin-bottom: 0px;">{sym_ngr} {txt_ngr}</h3>
                            <div style="font-size: 13px; color: #7f8c8d; margin-top: 5px;">Confidence: <b>{conf_ngr:.1f}%</b></div>
                        </div>
                    """, unsafe_allow_html=True)

                with col3:
                    st.markdown(f"""
                        <div class="result-box" style="border-top: 5px solid {c_tfi};">
                            <div class="result-title">Decision Tree + TF-IDF</div>
                            <h3 style="color: {c_tfi}; margin-bottom: 0px;">{sym_tfi} {txt_tfi}</h3>
                            <div style="font-size: 13px; color: #7f8c8d; margin-top: 5px;">Confidence: <b>{conf_tfi:.1f}%</b></div>
                        </div>
                    """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                
                # Detail Probabilitas (Progress Bars)
                with st.expander("🔍 Lihat Detail Probabilitas (Confidence) Tiap Kelas"):
                    st.markdown("<p style='font-size: 14px; color: #666;'>Sebaran tingkat keyakinan (confidence) model terhadap masing-masing kelas sentimen.</p>", unsafe_allow_html=True)
                    c1, c2, c3 = st.columns(3)
                    
                    def show_prob_bars(prob_dict, col_obj):
                        with col_obj:
                            val_pos = float(prob_dict.get('Positif', 0))
                            st.write(f"🟢 **Positif** ({val_pos*100:.1f}%)")
                            st.progress(val_pos)
                            
                            val_neg = float(prob_dict.get('Negatif', 0))
                            st.write(f"🔴 **Negatif** ({val_neg*100:.1f}%)")
                            st.progress(val_neg)
                            
                            val_net = float(prob_dict.get('Netral', 0))
                            st.write(f"⚪ **Netral** ({val_net*100:.1f}%)")
                            st.progress(val_net)
                            
                    show_prob_bars(prob_dict_bow, c1)
                    show_prob_bars(prob_dict_ngram, c2)
                    show_prob_bars(prob_dict_tfidf, c3)

                st.markdown("---")
                st.write("📝 **Teks setelah pre-processing:**")
                st.code(f"{final_text}")

    # ================= BATCH TEST =================
    st.markdown("---")
    st.markdown("### 🧪 Batch Test — Uji Model dengan Data Random")
    st.markdown("Ambil sampel acak dari `merged_comments.csv` dan prediksi sentimen menggunakan ketiga model secara bersamaan.")

    # Load merged data for batch test
    @st.cache_data
    def load_merged_csv():
        try:
            return pd.read_csv('merged_comments.csv')
        except:
            return None

    df_batch_source = load_merged_csv()

    if df_batch_source is None:
        st.error("⚠️ File `merged_comments.csv` tidak ditemukan!")
    else:
        col_batch1, col_batch2 = st.columns([1, 3])
        with col_batch1:
            n_sample = st.slider("Jumlah sampel", min_value=5, max_value=min(100, len(df_batch_source)), value=20, step=5)
        with col_batch2:
            source_filter = st.multiselect(
                "Filter sumber data",
                options=sorted(df_batch_source['source'].unique()),
                default=sorted(df_batch_source['source'].unique())
            )

        if st.button("🎲 Jalankan Batch Test", key="batch_test_btn"):
            # Filter by source
            df_filtered = df_batch_source[df_batch_source['source'].isin(source_filter)]
            if len(df_filtered) == 0:
                st.warning("⚠️ Tidak ada data dengan filter yang dipilih.")
            else:
                actual_n = min(n_sample, len(df_filtered))
                df_sample = df_filtered.sample(n=actual_n, random_state=np.random.randint(0, 100000)).reset_index(drop=True)

                with st.spinner(f"⏳ Memproses {actual_n} komentar..."):
                    results = []
                    for idx, row in df_sample.iterrows():
                        text_raw = str(row['text'])
                        cleaned = clean_text(text_raw)
                        final = remove_stopwords(cleaned)

                        feat_bow = vec_bow.transform([final])
                        feat_ngram = vec_ngram.transform([final])
                        feat_tfidf = vec_tfidf.transform([final])

                        p_bow = model_bow.predict(feat_bow)[0]
                        p_ngram = model_ngram.predict(feat_ngram)[0]
                        p_tfidf = model_tfidf.predict(feat_tfidf)[0]

                        # Confidence scores
                        c_bow = max(model_bow.predict_proba(feat_bow)[0]) * 100
                        c_ngram = max(model_ngram.predict_proba(feat_ngram)[0]) * 100
                        c_tfidf = max(model_tfidf.predict_proba(feat_tfidf)[0]) * 100

                        results.append({
                            'No': idx + 1,
                            'Komentar': text_raw[:120] + ('...' if len(text_raw) > 120 else ''),
                            'Sumber': row.get('source', '-'),
                            'BoW': p_bow,
                            'Conf BoW': f"{c_bow:.0f}%",
                            'N-Gram': p_ngram,
                            'Conf N-Gram': f"{c_ngram:.0f}%",
                            'TF-IDF': p_tfidf,
                            'Conf TF-IDF': f"{c_tfidf:.0f}%",
                        })

                    df_results = pd.DataFrame(results)

                st.success(f"✅ Batch test selesai — {actual_n} komentar diproses.")

                # Tampilkan tabel hasil
                st.dataframe(
                    df_results,
                    use_container_width=True,
                    hide_index=True,
                    height=min(400, 35 * actual_n + 38)
                )

                # Distribusi sentimen per model
                st.markdown("#### 📊 Distribusi Sentimen Hasil Batch Test")
                col_d1, col_d2, col_d3 = st.columns(3)

                sentiment_colors = {'Positif': '#4CAF50', 'Negatif': '#E53935', 'Netral': '#78909C'}

                for col_obj, model_name, col_key in zip(
                    [col_d1, col_d2, col_d3],
                    ['BoW', 'N-Gram', 'TF-IDF'],
                    ['BoW', 'N-Gram', 'TF-IDF']
                ):
                    with col_obj:
                        dist = df_results[col_key].value_counts().reset_index()
                        dist.columns = ['Sentimen', 'Jumlah']
                        fig_pie = px.pie(
                            dist, names='Sentimen', values='Jumlah',
                            color='Sentimen',
                            color_discrete_map=sentiment_colors,
                            hole=0.45
                        )
                        fig_pie.update_layout(
                            title=dict(text=f"DT + {model_name}", font=dict(size=14, color='#444'), x=0.5),
                            margin=dict(l=10, r=10, t=40, b=10),
                            height=280,
                            showlegend=True,
                            legend=dict(orientation='h', yanchor='bottom', y=-0.15, xanchor='center', x=0.5, font=dict(size=11)),
                            paper_bgcolor='rgba(0,0,0,0)',
                        )
                        fig_pie.update_traces(
                            textinfo='percent+value',
                            textfont=dict(size=12),
                            marker=dict(line=dict(color='white', width=2))
                        )
                        st.plotly_chart(fig_pie, use_container_width=True, config={'displayModeBar': False})

                # Agreement analysis
                agree_count = sum(1 for _, r in df_results.iterrows() if r['BoW'] == r['N-Gram'] == r['TF-IDF'])
                agree_pct = agree_count / actual_n * 100

                st.markdown(f"""
                    <div class="result-box" style="border-top: 5px solid #1565C0; margin-top: 10px; padding: 15px 20px;">
                        <div style="display: flex; align-items: center; justify-content: center; gap: 30px;">
                            <div>
                                <div class="result-title" style="font-size: 14px; font-weight: bold;">🤝 Kesepakatan Antar Model (Agreement)</div>
                                <h3 style="color: #1565C0; margin: 5px 0;">{agree_count}/{actual_n} komentar ({agree_pct:.1f}%)</h3>
                                <div style="font-size: 13px; color: #7f8c8d;">Ketiga model memberikan prediksi yang sama</div>
                            </div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
