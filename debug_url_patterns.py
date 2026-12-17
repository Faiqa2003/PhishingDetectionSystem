
import joblib
from pathlib import Path
from feature_extraction import extract_url_features

MODEL_DIR = Path(__file__).resolve().parent / "phishing_model"

vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")

urls = [
    "https://anthropic.skilljar.com/",
    "https://example.skilljar.com/",
    "https://www.skilljar.com/",
    "https://support.google.com/",
    "https://support.python.org/",
]

for url in urls:
    print("\n" + "=" * 75)
    print("URL:", url)

    features = extract_url_features(url)
    print("\nNumerical features:")
    for name, value in features.items():
        print(name, ":", round(value, 4) if isinstance(value, float) else value)

    vector = vectorizer.transform([url])
    names = vectorizer.get_feature_names_out()

    active = sorted(
        zip(vector.indices, vector.data),
        key=lambda item: item[1],
        reverse=True
    )[:15]

    print("\nTop 15 active TF-IDF features:")
    for index, score in active:
        print(names[index], ":", round(float(score), 5))
