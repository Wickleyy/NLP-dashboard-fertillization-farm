import joblib
import re
import warnings

# Mengabaikan warning dari scikit-learn jika ada perbedaan versi
warnings.filterwarnings('ignore')

# 1. Load Vectorizer dan Model
try:
    print("Memuat ketiga model dan vectorizer...")
    vec_bow = joblib.load('vectorizer_bow.pkl')
    model_bow = joblib.load('model_dt_bow.pkl')
    
    vec_ngram = joblib.load('vectorizer_ngram.pkl')
    model_ngram = joblib.load('model_dt_ngram.pkl')
    
    vec_tfidf = joblib.load('vectorizer_tfidf.pkl')
    model_tfidf = joblib.load('model_dt_tfidf.pkl')
    print("Semua model berhasil dimuat!\n")
except FileNotFoundError:
    print("File model tidak ditemukan!")
    print("Pastikan Anda telah menjalankan nlp_final.py terlebih dahulu untuk menghasilkan file .pkl")
    exit()

# 2. Fungsi Pre-processing yang sama dengan saat training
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

def predict_sentiment(text):
    # Membersihkan teks
    cleaned = clean_text(text)
    final_text = remove_stopwords(cleaned)
    
    # Ekstraksi fitur menggunakan vectorizer
    features_bow = vec_bow.transform([final_text])
    features_ngram = vec_ngram.transform([final_text])
    features_tfidf = vec_tfidf.transform([final_text])
    
    # Melakukan prediksi dengan model Decision Tree
    pred_bow = model_bow.predict(features_bow)[0]
    pred_ngram = model_ngram.predict(features_ngram)[0]
    pred_tfidf = model_tfidf.predict(features_tfidf)[0]
    return pred_bow, pred_ngram, pred_tfidf

# 3. Interaksi Prediksi
if __name__ == "__main__":
    print("="*50)
    print("   PREDIKSI SENTIMEN KOMENTAR PUPUK")
    print("="*50)
    print("Ketik 'keluar' atau 'exit' untuk berhenti.\n")
    
    def get_simbol(hasil):
        if hasil.lower() == 'positif':
            return "🟢"
        elif hasil.lower() == 'negatif':
            return "🔴"
        else:
            return "⚪"
            
    while True:
        try:
            komentar = input("Masukkan komentar: ")
        except KeyboardInterrupt:
            print("\nTerima kasih!")
            break
            
        if komentar.lower() in ['keluar', 'exit']:
            print("Terima kasih!")
            break
            
        if not komentar.strip():
            continue
            
        hasil_bow, hasil_ngram, hasil_tfidf = predict_sentiment(komentar)
        
        print(f"Decision Tree (BoW)     : {get_simbol(hasil_bow)} {hasil_bow.upper()}")
        print(f"Decision Tree (N-Grams) : {get_simbol(hasil_ngram)} {hasil_ngram.upper()}")
        print(f"Decision Tree (TF-IDF)  : {get_simbol(hasil_tfidf)} {hasil_tfidf.upper()}\n")
