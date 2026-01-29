import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv("data/dataset_clean.csv")

X = df["clean_text"]
y = df["sentiment"]

vectorizer = TfidfVectorizer(max_features=5000)
X_tfidf = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = MultinomialNB()
model.fit(X_train, y_train)

joblib.dump(model, "model/model_naive_bayes.pkl")
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")

print("Model berhasil dilatih dan disimpan.")
