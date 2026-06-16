import os
import pandas as pd
from collections import Counter


DATA_PATH = "data/raw"


def check_files():
    print("=== 1. Checking dataset directory ===")
    if not os.path.exists(DATA_PATH):
        print("❌ data/raw not found")
        return False

    files = os.listdir(DATA_PATH)
    print(f"Found {len(files)} files:")
    for f in files:
        print(" -", f)

    return len(files) > 0


def load_sample():
    print("\n=== 2. Loading sample data ===")

    # 尝试自动找 csv
    csv_files = [f for f in os.listdir(DATA_PATH) if f.endswith(".csv")]

    if not csv_files:
        print("❌ No CSV files found in data/raw/")
        return None

    file_path = os.path.join(DATA_PATH, csv_files[0])
    print("Loading:", file_path)

    df = pd.read_csv(file_path)
    print("Shape:", df.shape)

    return df


def analyze(df):
    print("\n=== 3. Column check ===")
    print(df.columns.tolist())

    required_cols = [
        "query",
        "product_id",
        "product_title",
        "esci_label",
    ]

    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        print("❌ Missing columns:", missing)
    else:
        print("✅ All required columns exist")

    print("\n=== 4. ESCI distribution ===")
    if "esci_label" in df.columns:
        print(Counter(df["esci_label"].astype(str)))

    print("\n=== 5. Missing values ===")
    print(df.isnull().sum().sort_values(ascending=False).head(10))


def main():
    if not check_files():
        return

    df = load_sample()
    if df is None:
        return

    analyze(df)


if __name__ == "__main__":
    main()
