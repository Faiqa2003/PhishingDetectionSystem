
import numpy as np
import app
from scipy.sparse import csr_matrix, hstack

urls = [
    "https://anthropic.skilljar.com/",
    "https://example.skilljar.com/",
    "https://www.skilljar.com/",
    "https://support.google.com/",
    "https://support.python.org/",
]


def phishing_score(matrix):
    class_index = list(app.model.classes_).index(1)
    return float(app.model.predict_proba(matrix)[0][class_index]) * 100


print("\nFEATURE ABLATION TEST")
print("=" * 100)

for url in urls:
    features = app.extract_url_features(url)

    numeric = csr_matrix(
        [[features[c] for c in app.feature_columns]],
        dtype=np.float32
    )

    text = app.tfidf.transform([url])

    empty_numeric = csr_matrix((1, numeric.shape[1]))
    empty_text = csr_matrix((1, text.shape[1]))

    full = hstack([numeric, text], format="csr")
    numeric_only = hstack([numeric, empty_text], format="csr")
    tfidf_only = hstack([empty_numeric, text], format="csr")

    print("\nURL:", url)
    print("Full features:  {:.2f}%".format(phishing_score(full)))
    print("Numeric only:   {:.2f}%".format(phishing_score(numeric_only)))
    print("TF-IDF only:    {:.2f}%".format(phishing_score(tfidf_only)))
