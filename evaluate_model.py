import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/dataset_clean.csv")

X = df["clean_text"]
y = df["sentiment"]

model = joblib.load("model/model_naive_bayes.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

X_tfidf = vectorizer.transform(X)

_, X_test, _, y_test = train_test_split(
    X_tfidf, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
