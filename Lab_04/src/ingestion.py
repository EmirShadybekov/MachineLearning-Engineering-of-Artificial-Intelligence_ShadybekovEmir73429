import pandas as pd
from sklearn.datasets import fetch_openml


def load_raw_data() -> pd.DataFrame:
    print("\nIngesting raw UCI Adult dataset from OpenML...")
    dataset = fetch_openml(name='adult', version=2, as_frame=True)
    raw_df = dataset.frame.copy()

    if 'class' in raw_df.columns and 'income' not in raw_df.columns:
        raw_df.rename(columns={'class': 'income'}, inplace=True)

    rows, cols = raw_df.shape
    print(f"  Ingested raw data shape: {rows} rows, {cols} columns")
    assert rows == 48842, f"Expected 48842 rows, got {rows}"
    assert cols == 15, f"Expected 15 columns, got {cols}"
    print(f"  Verified row count: {rows} and column count: {cols}")

    return raw_df

if __name__ == "__main__":
    df = load_raw_data()
    print("Columns:", list(df.columns))
    print("Sample:\n", df.head(3))
