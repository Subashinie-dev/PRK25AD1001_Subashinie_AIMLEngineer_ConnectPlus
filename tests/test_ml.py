
import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733

def test_threshold_custom_boundary():
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]


def split_and_scale(X, y, test_size=0.25, seed=42):
    """Split first (stratified), then fit the scaler on the TRAINING rows only."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    scaler = StandardScaler().fit(X_train)

    return (
        scaler.transform(X_train),
        scaler.transform(X_test),
        y_train,
        y_test,
        scaler
    )

def test_scaler_fits_training_data_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12

    X_train, X_test, y_train, y_test, scaler = ml_utils.split_and_scale(X, y)

    assert len(X_train) == 30
    assert len(X_test) == 10
    assert sum(y_test) == 3
    assert all(abs(value) < 1e-6 for value in X_train.mean(axis=0))

def test_encode_labels_normalizes_input():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


def test_encode_labels_invalid_value():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])

def test_confusion_counts():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]

    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)

def test_precision_recall():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]

    assert ml_utils.precision_recall(y_true, y_pred) == (0.667, 0.5)


def test_precision_recall_zero_denominator():
    assert ml_utils.precision_recall([1, 1, 0], [0, 0, 0]) == (0.0, 0.0)

def test_f1_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572


def test_f1_both_zero():
    assert ml_utils.f1(0.0, 0.0) == 0.0

def test_encode_labels_empty_input():
    assert ml_utils.encode_labels([]) == []

def test_load_raw_with_temporary_csv(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("name,age\nAnu,21\nRavi,22\n")

    df = prep.load_raw(str(csv_file))

    assert len(df) == 2
    assert list(df.columns) == ["name", "age"]