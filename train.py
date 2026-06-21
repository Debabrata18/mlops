import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

import joblib

# Load Dataset
df = pd.read_csv("train.csv")

# Keep only required columns
df = df[
    [
        "Survived",
        "Pclass",
        "Sex",
        "Age",
        "Fare"
    ]
]

# Remove missing values
df = df.dropna()

# Convert text to numbers
df["Sex"] = df["Sex"].map({
    "male": 0,
    "female": 1
})

# Features (Clues)
X = df.drop("Survived", axis=1)

# Target (Answer)
y = df["Survived"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Model
model = RandomForestClassifier(
    n_estimators=5,
    random_state=42
)

# Train Model
model.fit(
    X_train,
    y_train
)

# Make Predictions
y_pred = model.predict(
    X_test
)

# Check Accuracy
accuracy = accuracy_score(
    y_test,
    y_pred
)

print("Accuracy =", accuracy)

# Save Model
joblib.dump(model, "model_v1.pkl")

print("Model Saved Successfully!")