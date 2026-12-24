
import pandas as pd
import json
import urllib.request
import urllib.error
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Apply the same cleaning as model training
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

df = df.drop("customerID", axis=1)

# Apply the same encoding as model training
for column in df.select_dtypes(include=["object", "str"]).columns:
    encoder = LabelEncoder()
    df[column] = encoder.fit_transform(df[column])

# Select one customer
customer = df.drop("Churn", axis=1).iloc[0]

# Convert values into JSON-compatible numbers
customer_data = {
    key: int(value) if hasattr(value, "item") and isinstance(value.item(), int)
    else float(value) if hasattr(value, "item")
    else value
    for key, value in customer.items()
}

# Send prediction request
url = "http://127.0.0.1:5000/predict"
payload = json.dumps(customer_data).encode("utf-8")

req = urllib.request.Request(
    url,
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST"
)

try:
    with urllib.request.urlopen(req) as response:
        print("Status:", response.status)
        print("Prediction:", response.read().decode())

except urllib.error.HTTPError as error:
    print("Error:", error.code)
    print(error.read().decode())
