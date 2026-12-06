# CodeAlpha Task 1: Iris Flower Classification
# Run: python iris_classification.py

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
import joblib

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "iris.csv"
OUTPUT = BASE / "outputs"
OUTPUT.mkdir(exist_ok=True)

# 1. Load data
df = pd.read_csv(DATA)
print("\\nFirst five rows:")
print(df.head())
print("\\nDataset information:")
print(df.info())
print("\\nMissing values:")
print(df.isnull().sum())

# 2. Prepare features (X) and target (y)
features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
X = df[features]
y = df["species"]

# 3. Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"\\nAccuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
print("\\nClassification report:")
print(classification_report(y_test, predictions))

# 6. Save confusion matrix
ConfusionMatrixDisplay.from_predictions(y_test, predictions, cmap="Blues")
plt.title("Iris Classification - Confusion Matrix")
plt.tight_layout()
plt.savefig(OUTPUT / "iris_confusion_matrix.png", dpi=150)
plt.close()

# 7. Save trained model
joblib.dump(model, OUTPUT / "iris_model.joblib")

# 8. Example prediction
sample = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=features)
print("\\nExample prediction:", model.predict(sample)[0])
print("\\nSaved model and graph in the outputs folder.")
