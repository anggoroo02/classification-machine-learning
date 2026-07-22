from pathlib import Path
import pandas as pd

# Menentukan lokasi folder project
BASE_DIR = Path(__file__).resolve().parent.parent

# Lokasi dataset
DATA_PATH = BASE_DIR / "data" / "Train.csv"


def load_dataset():
    """
    Memuat dataset dari folder data.
    """

    df = pd.read_csv(DATA_PATH)

    return df


def inspect_dataset(df):
    """
    Menampilkan informasi dasar dataset.
    """

    print("=" * 60)
    print("DATASET INFORMATION")
    print("=" * 60)

    print(f"Jumlah Baris  : {df.shape[0]}")
    print(f"Jumlah Kolom  : {df.shape[1]}")

    print("\nNama Kolom")
    print(df.columns.tolist())

    print("\nTipe Data")
    print(df.dtypes)

    print("\nJumlah Missing Value")
    print(df.isna().sum())

    print("\n5 Data Pertama")
    print(df.head())


if __name__ == "__main__":
    dataframe = load_dataset()
    inspect_dataset(dataframe)