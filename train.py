
import pandas as pd
import json
import os

from prep import load_raw, clean_customers

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# 1. Feature definitions

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

CATEGORICAL = [
    "plan",
    "payment_mode"
]

FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


# 2. Split the dataset

def split_data(df, features=FEATURES):

    X_train, X_test, y_train, y_test = train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42
    )

    return X_train, X_test, y_train, y_test


# 3. Build preprocessing and model pipeline

def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipe


# 4. Evaluate the model

def evaluate(pipe, X_test, y_test):

    predictions = pipe.predict(X_test)

    results = {
        "accuracy": round(accuracy_score(y_test, predictions), 3),
        "precision": round(precision_score(y_test, predictions, zero_division=0), 3),
        "recall": round(recall_score(y_test, predictions, zero_division=0), 3),
        "f1": round(f1_score(y_test, predictions, zero_division=0), 3),
        "confusion": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist()
    }

    return results


# 5. Fairness report

def group_report(y_true, y_pred, groups):

    data = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    rows = []

    for group, subset in data.groupby("group"):

        actual_churners = (subset["actual"] == 1).sum()

        correct_churners = (
            (subset["actual"] == 1) &
            (subset["predicted"] == 1)
        ).sum()

        recall = (
            correct_churners / actual_churners
            if actual_churners > 0 else 0.0
        )

        rows.append({
            "group": group,
            "customers": len(subset),
            "actual_churn_pct": round(subset["actual"].mean() * 100, 1),
            "predicted_churn_pct": round(subset["predicted"].mean() * 100, 1),
            "recall": round(recall, 3)
        })

    return pd.DataFrame(rows).set_index("group")


# 6. Main function

def main():

    # Load and clean data
    raw = load_raw("data/customers.csv")
    df = clean_customers(raw)

    # Split data
    X_train, X_test, y_train, y_test = split_data(df)

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    # Define four models
    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),

        "logistic": LogisticRegression(max_iter=1000),

        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

    # Train and evaluate four models
    all_metrics = {}

    for name, model in models.items():

        pipe = build_pipeline(model)

        pipe.fit(X_train, y_train)

        results = evaluate(pipe, X_test, y_test)

        all_metrics[name] = results

        print(name, results)

    # Five-fold cross-validation for balanced logistic regression
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    balanced_pipe = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )

    scores = cross_val_score(
        balanced_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print(
        "Cross-validation F1:",
        round(scores.mean(), 3),
        "+/-",
        round(scores.std(), 3)
    )

    # Leakage experiment
    X_train_leak = X_train.copy()
    X_test_leak = X_test.copy()

    X_train_leak["final_bill_raised"] = df.loc[
        X_train.index, "final_bill_raised"
    ]

    X_test_leak["final_bill_raised"] = df.loc[
        X_test.index, "final_bill_raised"
    ]

    leak_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=CATEGORICAL + ["final_bill_raised"]
    )

    leak_pipe.fit(X_train_leak, y_train)

    leak_results = evaluate(leak_pipe, X_test_leak, y_test)

    all_metrics["leakage"] = leak_results

    print("Leakage experiment:", leak_results)

    # Fairness report using balanced logistic regression
    balanced_pipe.fit(X_train, y_train)

    balanced_predictions = balanced_pipe.predict(X_test)

    groups = df.loc[X_test.index, "area_type"]

    report = group_report(
        y_test,
        balanced_predictions,
        groups
    )

    print("Fairness Report:")
    print(report)

    # Save all five model results
    os.makedirs("out", exist_ok=True)

    with open("out/metrics.json", "w") as file:
        json.dump(all_metrics, file, indent=4)

    print("Model metrics saved to out/metrics.json")


if __name__ == "__main__":
    main()
