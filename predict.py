import joblib
from preprocessing import clean_text

model = joblib.load("model/model_naive_bayes.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

texts = [
    "Materinya sangat bagus dan mudah dipahami",
    "Pelayanannya lama dan mengecewakan"
]

cleaned = [clean_text(t) for t in texts]
vect = vectorizer.transform(cleaned)
pred = model.predict(vect)

for t, p in zip(texts, pred):
    print(f"Teks: {t}")
    print(f"Prediksi Sentimen: {p}\n")
