import pandas as pd
import re
import sys

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import confusion_matrix

def clean_text(text):

    text = text.lower()

    text = re.sub(r"[^a-z0-9 ]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()

def build_text_model():

    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2)
        )),
        ("nb", MultinomialNB(alpha=0.1))
    ])

def train_and_evaluate(df):

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42
    )

    model = build_text_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    cm = confusion_matrix(y_test, predictions, labels=CATEGORIES)
    print("Confusion Matrix:")
    print(cm)

    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions), 3),
        "macro_f1": round(
            f1_score(y_test, predictions, average="macro"), 3
        )
    }

    return model, metrics, X_test, y_test

def top_words(model, category, n=5):

    tfidf = model.named_steps["tfidf"]
    nb = model.named_steps["nb"]

    features = tfidf.get_feature_names_out()

    category_index = list(nb.classes_).index(category)

    word_scores = nb.feature_log_prob_[category_index]

    sorted_indices = sorted(
        range(len(features)),
        key=lambda i: (-word_scores[i], features[i])
    )

    return [features[i] for i in sorted_indices[:n]]

def predict_ticket(model, text, min_confidence=0.5):
    probabilities = model.predict_proba([text])[0]

    best_index = probabilities.argmax()
    best_probability = probabilities[best_index]
    best_category = model.classes_[best_index]

    if best_probability < min_confidence:
        return "needs_human", round(best_probability, 2)

    return best_category, round(best_probability, 2)

CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed"
]

def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1

    df = pd.read_csv("data/tickets.csv")

    model = build_text_model()
    model.fit(df["text"], df["category"])

    ticket_text = " ".join(argv)

    category, probability = predict_ticket(model, ticket_text)

    if category == "needs_human":
        print(f"needs_human ({probability:.2f}) - send to a support agent")
    else:
        print(f"{category} ({probability:.2f})")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())