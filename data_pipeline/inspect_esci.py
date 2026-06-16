import pandas as pd

PRODUCT_PATH = "data/raw/esci/products.parquet"
EXAMPLE_PATH = "data/raw/esci/examples.parquet"


def load_data():
    print("Loading products...")
    products = pd.read_parquet(PRODUCT_PATH)

    print("Loading examples...")
    examples = pd.read_parquet(EXAMPLE_PATH)

    return products, examples


def inspect(df, name):
    print("\n========================")
    print(f"{name} shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nSample:")
    print(df.head(3))


def main():
    products, examples = load_data()

    inspect(products, "PRODUCTS")
    inspect(examples, "EXAMPLES")


if __name__ == "__main__":
    main()
