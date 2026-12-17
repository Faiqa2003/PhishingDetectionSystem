
import numpy as np
from scipy.sparse import csr_matrix, hstack
import app

urls = [
    "https://anthropic.skilljar.com/",
    "https://www.skilljar.com/",
    "https://support.google.com/",
    "https://support.python.org/",
]


def score(matrix):
    index = list(app.model.classes_).index(1)
    return float(app.model.predict_proba(matrix)[0][index]) * 100


print("\nNUMERICAL FEATURE SENSITIVITY")
print("=" * 85)

for url in urls:
    features = app.extract_url_features(url)

    numeric = np.array(
        [[features[c] for c in app.feature_columns]],
        dtype=np.float32
    )

    text = app.tfidf.transform([url])
    original = hstack(
        [csr_matrix(numeric), text], format="csr"
    )

    baseline = score(original)

    print("\nURL:", url)
    print("Original score: {:.2f}%".format(baseline))
    print("-" * 65)

    changes = []

    for i, name in enumerate(app.feature_columns):
        modified = numeric.copy()
        modified[0, i] = 0

        matrix = hstack(
            [csr_matrix(modified), text], format="csr"
        )

        changed_score = score(matrix)

        changes.append((
            name,
            numeric[0, i],
            changed_score,
            changed_score - baseline
        ))

    changes.sort(key=lambda x: abs(x[3]), reverse=True)

    print("Top 10 numerical feature changes:")

    for name, value, new_score, difference in changes[:10]:
        print(
            "{} | Original: {} | New score: {:.2f}% | Change: {:+.2f}%".format(
                name, value, new_score, difference
            )
        )
