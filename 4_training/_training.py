import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

print("=" * 50)
print("MODEL TRAINING")
print("=" * 50)

# Check if dataset exists
if not os.path.exists("../3_dataset_collection/gesture_data.csv"):
    print("ERROR: Dataset not found!")
    print("First run: python 3_dataset_collection/collect_dataset.py")
    exit(1)

# Load dataset
print("Loading dataset...")
data = pd.read_csv("../3_dataset_collection/gesture_data.csv")

print(f"Dataset shape: {data.shape}")
print(f"Columns: {data.shape[1]} (63 features + 1 label)")
print(f"\nGesture distribution:")
print(data['label'].value_counts())

# Split features and labels
X = data.iloc[:, :-1]  # All columns except last (63 features)
y = data.iloc[:, -1]   # Last column is label

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Train model
print("\nTraining Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n✅ Model Accuracy: {accuracy * 100:.2f}%")
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "gesture_model.pkl")
print("\n✅ Model saved: gesture_model.pkl")

# Also save in parent folder for easy access
import shutil
if os.path.exists("../5_realtime_system/"):
    shutil.copy("gesture_model.pkl", "../5_realtime_system/gesture_model.pkl")
    print("✅ Model copied to realtime system folder")