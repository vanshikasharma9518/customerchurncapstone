
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("graphs", exist_ok=True)

# Load dataset
print("Loading dataset...")

df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

print("Dataset shape:", df.shape)

# Clean missing values
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Remove customer ID
df = df.drop("customerID", axis=1)

# Convert text columns into numbers
for column in df.select_dtypes(
    include=["object", "str"]
).columns:
    encoder = LabelEncoder()
    df[column] = encoder.fit_transform(df[column])

# Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Logistic Regression
print("\nTraining Logistic Regression...")

lr_model = LogisticRegression(max_iter=2000)

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

lr_accuracy = accuracy_score(
    y_test, lr_predictions
)

# Train Random Forest
print("Training Random Forest...")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_accuracy = accuracy_score(
    y_test, rf_predictions
)

# Train baseline model
print("Training Baseline Model...")

dummy_model = DummyClassifier(
    strategy="most_frequent"
)

dummy_model.fit(X_train, y_train)

dummy_predictions = dummy_model.predict(X_test)

dummy_accuracy = accuracy_score(
    y_test, dummy_predictions
)

# Compare model accuracy
print("\n========== MODEL COMPARISON ==========")

print("Baseline Accuracy:", round(dummy_accuracy, 4))
print("Logistic Regression Accuracy:", round(lr_accuracy, 4))
print("Random Forest Accuracy:", round(rf_accuracy, 4))

# Select best model
models = {
    "Baseline": (dummy_model, dummy_accuracy),
    "Logistic Regression": (lr_model, lr_accuracy),
    "Random Forest": (rf_model, rf_accuracy)
}

best_name = max(
    models,
    key=lambda name: models[name][1]
)

best_model = models[best_name][0]

print("\nBest Model:", best_name)

if best_name == "Baseline":
    print("WARNING: Neither machine learning model beat the baseline.")

# Save best model
joblib.dump(
    best_model,
    "models/churn_model.pkl"
)

joblib.dump(
    list(X.columns),
    "models/model_columns.pkl"
)

print("Model saved successfully!")

# Classification report for selected model
best_predictions = best_model.predict(X_test)

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        best_predictions
    )
)

# Generate model comparison graph
plt.figure(figsize=(9, 5))

sns.barplot(
    x=["Baseline", "Logistic Regression", "Random Forest"],
    y=[dummy_accuracy, lr_accuracy, rf_accuracy]
)

plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

plt.tight_layout()

plt.savefig(
    "graphs/model_comparison.png"
)

plt.close()

print("\nModel comparison graph saved!")

print("\nModel training completed successfully!")
