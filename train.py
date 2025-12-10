import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

def main():
    # 1. Load dataset
    df = pd.read_csv("data/spam.csv", encoding="latin-1")
    
    # 2. Keep only necessary columns (v1 = label, v2 = text)
    df = df[['v1', 'v2']]
    df.columns = ['label', 'text']

    # 3. Split into features and labels
    X = df['text']
    y = df['label']

    # 4. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 5. Convert text to vectors (TF-IDF)
    vectorizer = TfidfVectorizer(stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 6. Train Naive Bayes classifier
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    # 7. Evaluate model
    y_pred = model.predict(X_test_vec)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print()
    print(classification_report(y_test, y_pred))

    # 8. Save model + vectorizer
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/spam_classifier.joblib")
    joblib.dump(vectorizer, "models/vectorizer.joblib")

if __name__ == "__main__":
    main()
