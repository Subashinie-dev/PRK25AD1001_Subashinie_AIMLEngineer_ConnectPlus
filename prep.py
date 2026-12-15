
import sys
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

def load_raw(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df

def clean_customers(raw):
    clean = raw.copy()

    for column in clean.columns:
        clean[column]= clean[column].str.strip()

    clean["plan"]=clean["plan"].str.title()
    clean["area_type"]=clean["area_type"].str.title()

    clean["monthly_fee"] = (
        clean["monthly_fee"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(int)
    )

    # R4: Convert churned Yes/No into 1/0
    clean["churned"] = clean["churned"].str.lower().map({
        "yes": 1,
        "no": 0
    })

    # Drop rows where churned is unknown
    clean = clean.dropna(subset=["churned"])

    clean["churned"] = clean["churned"].astype(int)

    # R5: Remove duplicate customer IDs, keeping the first
    clean = clean.drop_duplicates(subset=["customer_id"], keep="first")

    # R6: Keep tenure_months values of at least 1
    clean["tenure_months"] = pd.to_numeric(
        clean["tenure_months"], errors="coerce"
    )
    clean = clean[clean["tenure_months"] >= 1]
    clean["tenure_months"] = clean["tenure_months"].astype(int)

    # R7: Convert avg_speed_mbps to numeric; missing values become NaN
    clean["avg_speed_mbps"] = pd.to_numeric(
        clean["avg_speed_mbps"], errors="coerce"
    )

    # R8: Convert the three columns into integers
    int_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for column in int_columns:
        clean[column] = pd.to_numeric(clean[column]).astype(int)

    # Return the original 13 columns in their original order
    clean = clean[raw.columns]

    # Reset the index
    clean = clean.reset_index(drop=True)

    return clean


def churn_rate_by(df, column):
    churn_rate = df.groupby(column)["churned"].mean() * 100

    return churn_rate.round(1).sort_index()


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    # Use the provided path or the default path
    path = argv[0] if argv else "data/customers.csv"

    # Load and clean the data
    raw = load_raw(path)
    clean = clean_customers(raw)

    # Create output folder
    out_dir = Path("out")
    out_dir.mkdir(exist_ok=True)

    # Print exactly four required lines
    churn_percentage = clean["churned"].mean() * 100

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {churn_percentage:.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")

    # Save cleaned customer data
    clean.to_csv(out_dir / "customers_clean.csv", index=False)

    # Create two bar charts
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    payment_churn = churn_rate_by(clean, "payment_mode")
    payment_churn.plot(kind="bar", ax=axes[0], title="Churn Rate by Payment Mode")

    support_churn = churn_rate_by(clean, "support_calls_last_3m")
    support_churn.plot(kind="bar", ax=axes[1], title="Churn Rate by Support Calls")

    axes[0].set_ylabel("Churn Rate (%)")
    axes[1].set_ylabel("Churn Rate (%)")

    plt.tight_layout()
    plt.savefig(out_dir / "eda.png")
    plt.close()

        # Additional chart: Churn rate by plan
    plan_churn = churn_rate_by(clean, "plan")

    plt.figure(figsize=(7, 5))
    plan_churn.plot(kind="bar", title="Churn Rate by Plan")

    plt.xlabel("Plan")
    plt.ylabel("Churn Rate (%)")
    plt.tight_layout()

    plt.savefig(out_dir / "churn_by_plan.png")
    plt.close()

    return 0

if __name__ == "__main__":
    sys.exit(main())