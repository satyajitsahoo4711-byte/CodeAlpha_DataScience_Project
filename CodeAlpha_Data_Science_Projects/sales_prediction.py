# CodeAlpha Task 2: Sales Prediction using Python
# Run: python sales_prediction.py

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import urllib.request
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
OUTPUT = BASE / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT.mkdir(exist_ok=True)
DATA = DATA_DIR / "Advertising.csv"
DATA_URL = "https://raw.githubusercontent.com/ibvandersluis/islr/master/Advertising.csv"

# 1. Download public dataset once; reuse local copy afterwards
if not DATA.exists():
    print("Downloading Advertising dataset...")
    urllib.request.urlretrieve(DATA_URL, DATA)

# 2. Load and inspect
df = pd.read_csv(DATA)
# Some copies include an extra index column; remove it if present.
df = df.loc[:, ~df.columns.astype(str).str.match(r"^Unnamed")]
df.columns = [str(c).strip().lower() for c in df.columns]
print("\\nFirst five rows:")
print(df.head())
print("\\nDataset shape:", df.shape)
print("\\nMissing values:")
print(df.isnull().sum())

# 3. Clean data
required = ["tv", "radio", "newspaper", "sales"]
df = df[required].apply(pd.to_numeric, errors="coerce").dropna()

# 4. Explore correlations
print("\\nCorrelation with sales:")
print(df.corr(numeric_only=True)["sales"].sort_values(ascending=False))

# 5. Prepare features and target
X = df[["tv", "radio", "newspaper"]]
y = df["sales"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 7. Predict and evaluate
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)
print(f"\\nMAE: {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R-squared: {r2:.3f}")

# 8. Save actual vs predicted graph
plt.figure(figsize=(7, 5))
plt.scatter(y_test, predictions)
low = min(y_test.min(), predictions.min())
high = max(y_test.max(), predictions.max())
plt.plot([low, high], [low, high], linestyle="--")
plt.xlabel("Actual sales")
plt.ylabel("Predicted sales")
plt.title("Sales Prediction: Actual vs Predicted")
plt.tight_layout()
plt.savefig(OUTPUT / "sales_actual_vs_predicted.png", dpi=150)
plt.close()

# 9. Save model and feature coefficients
joblib.dump(model, OUTPUT / "sales_model.joblib")
pd.DataFrame({"feature": X.columns, "coefficient": model.coef_}).to_csv(
    OUTPUT / "sales_model_coefficients.csv", index=False
)

# 10. Example prediction (TV=150, Radio=25, Newspaper=20)
example = pd.DataFrame([[150, 25, 20]], columns=["tv", "radio", "newspaper"])
print("\\nExample predicted sales:", round(model.predict(example)[0], 2))
print("\\nSaved model, graph and coefficients in the outputs folder.")
