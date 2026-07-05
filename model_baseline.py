import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# === LOAD CSV ===
df = pd.read_csv("./results_from_cropped4/g2_force.csv")

# === FILTER: only use samples with force ≤ 3 N and G² > 0 ===
df = df[(df["force_n"] <= 3.0) & (df["g_square_mean"] > 300)]

# === EXTRACT FEATURES ===
X = df["g_square_mean"].values.reshape(-1, 1)
y = df["force_n"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# === BASELINE 1: Linear Regression ===
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
y_pred_linear = linear_model.predict(X_test)

# === BASELINE 2: Polynomial Regression (degree 2) ===
poly = PolynomialFeatures(degree=2)
X_poly_train = poly.fit_transform(X_train)
X_poly_test = poly.transform(X_test)

poly_model = LinearRegression()
poly_model.fit(X_poly_train, y_train)
y_pred_poly = poly_model.predict(X_poly_test)

# === BASELINE 3: Support Vector Regression (SVR) ===
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()

svr = SVR(kernel='rbf', C=10, epsilon=0.1)
svr.fit(X_train_scaled, y_train_scaled)
y_pred_svr_scaled = svr.predict(X_test_scaled)
y_pred_svr = scaler_y.inverse_transform(y_pred_svr_scaled.reshape(-1, 1)).flatten()

# === EVALUATION FUNCTION ===
def evaluate_model(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"\n{name} Performance:")
    print(f"MAE:  {mae:.4f} N")
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: {rmse:.4f} N")
    print(f"R²:   {r2:.4f}")
    return mae, mse, rmse, r2

# === EVALUATE ALL MODELS ===
evaluate_model("Linear Regression", y_test, y_pred_linear)
evaluate_model("Polynomial Regression (deg=2)", y_test, y_pred_poly)
evaluate_model("SVR", y_test, y_pred_svr)

# === OPTIONAL PLOT ===
plt.figure(figsize=(10, 5))
plt.scatter(X_test, y_test, color='black', label='True Force', alpha=0.5)
plt.scatter(X_test, y_pred_linear, color='blue', label='Linear')
plt.scatter(X_test, y_pred_poly, color='green', label='Poly deg=2')
plt.scatter(X_test, y_pred_svr, color='red', label='SVR')
plt.xlabel("G² Value")
plt.ylabel("Force (N)")
plt.title("Baseline Models: G² → Force (≤ 3 N)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
