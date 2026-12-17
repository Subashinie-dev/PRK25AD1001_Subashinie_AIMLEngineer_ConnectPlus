# Bug Fix Documentation

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | `encode_labels()` | Uppercase letters and extra spaces cause errors. | Direct dictionary lookup without normalization. | Used `.strip().lower()` before lookup. | Added tests with uppercase and extra spaces. |
| 2 | `split_and_scale()` | Data leakage occurs during scaling. | Scaler was fitted on the complete dataset before splitting. | Split data first and fitted scaler only on training data. | Added a test to check training data scaling. |
| 3 | `apply_threshold()` | Probability equal to the threshold is incorrectly classified as 0. | Used `>` instead of `>=`. | Changed the condition to `>=`. | Added a test for probability exactly equal to the threshold. |
| 4 | `confusion_counts()` | False positives and false negatives are counted incorrectly. | FP and FN conditions were reversed. | Corrected the FP and FN conditions. | Added a test with known actual and predicted labels. |
| 5 | `precision_recall()` | Zero denominator causes `ZeroDivisionError`. | No check before division. | Added zero-denominator handling. | Added a test with no predicted positive cases. |
| 6 | `f1()` | F1-score is calculated incorrectly. | Used arithmetic mean instead of harmonic mean. | Implemented the correct harmonic mean formula. | Added tests with known precision and recall values. |