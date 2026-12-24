
import os
import pandas as pd
import urllib.request

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_data():
    os.makedirs("data", exist_ok=True)

    if not os.path.exists(DATA_PATH):
        print("Dataset not found. Downloading...")

        urllib.request.urlretrieve(DATA_URL, DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    if len(df) != 7043 or "Churn" not in df.columns:
        raise ValueError("Downloaded dataset is not the expected IBM Telco dataset.")

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    return df


if __name__ == "__main__":
    load_data()
