import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# =========================
# Download resource NLTK
# =========================
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# =========================
# Inisialisasi stopword & stemmer
# =========================
stop_words = set(stopwords.words('indonesian'))
stemmer = StemmerFactory().create_stemmer()

# =========================
# Fungsi preprocessing
# =========================
def clean_text(text):
    # Handle jika data kosong / NaN
    if pd.isna(text):
        return ""

    # Case folding
    text = text.lower()

    # Hapus karakter selain huruf
    text = re.sub(r'[^a-z\s]', '', text)

    # Tokenizing
    tokens = word_tokenize(text)

    # Stopword removal
    tokens = [t for t in tokens if t not in stop_words]

    # Stemming
    tokens = [stemmer.stem(t) for t in tokens]

    return " ".join(tokens)

# =========================
# Main process
# =========================
if __name__ == "__main__":
    df = pd.read_csv("data/dataset_sentimen.csv")

    # Pastikan kolom ada
    if "review_text" not in df.columns:
        raise ValueError("Kolom 'review_text' tidak ditemukan di dataset")

    df["clean_text"] = df["review_text"].apply(clean_text)

    df.to_csv("data/dataset_clean.csv", index=False)
    print("✅ Preprocessing selesai. File dataset_clean.csv berhasil dibuat.")
