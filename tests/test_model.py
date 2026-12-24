
import os
import joblib
import pandas as pd

def test_model_exists():
    assert os.path.exists("models/churn_model.pkl")

def test_model_prediction():
    model = joblib.load("models/churn_model.pkl")
    columns = joblib.load("models/model_columns.pkl")

    data = pd.read_csv(
        "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    )
    data["TotalCharges"] = data["TotalCharges"].fillna(
        data["TotalCharges"].median()
    )

    data = data.drop("customerID", axis=1)

    for column in data.select_dtypes(include=["object", "str"]).columns:
        data[column] = data[column].astype("category").cat.codes

    X = data[columns]
    prediction = model.predict(X.head(5))

    assert len(prediction) == 5
    assert all(value in [0, 1] for value in prediction)
