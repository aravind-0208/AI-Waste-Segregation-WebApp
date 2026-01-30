import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

data = pd.read_csv("data.csv")

vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    stop_words="english"
)

X = vectorizer.fit_transform(data["item"])
y = data["category"]

model = MultinomialNB()
model.fit(X, y)

with open("waste_model.pkl", "wb") as f:
    pickle.dump((model, vectorizer), f)

print("✅ Advanced ML model trained successfully")
