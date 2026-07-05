import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense, Concatenate
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.optimizers import Adam
CUSTOM_COLORS = [
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#d62728",  # red
    "#9467bd",  # purple
]

mpl.rcParams.update({
    "axes.prop_cycle": mpl.cycler(color=CUSTOM_COLORS),
    "figure.figsize": (7, 5),
    "axes.grid": True,
    "grid.alpha": 0.4,
    "grid.linestyle": "--",
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "lines.linewidth": 2,
})

# === CONFIG ===
CSV_PATH = "./results_from_cropped5/g2_force.csv"
IMAGE_DIR = "./all_images_flat3/"

# === LOAD DATA ===
df = pd.read_csv(CSV_PATH)

X_img, X_g2, y = [], [], []

for _, row in df.iterrows():
    image_file = row["filename"]
    img_path = os.path.join(IMAGE_DIR, image_file)
    if os.path.exists(img_path):
        img = load_img(img_path, color_mode="grayscale", target_size=(32, 32))
        img_array = img_to_array(img) / 255.0
        X_img.append(img_array)
        X_g2.append([row["g_square_mean"]])
        y.append(row["force_n"])

X_img = np.array(X_img)
X_g2 = np.array(X_g2)
y = np.array(y)

# === NORMALIZATION ===
g2_scaler = MinMaxScaler()
force_scaler = MinMaxScaler()

X_g2_scaled = g2_scaler.fit_transform(X_g2)
y_scaled = force_scaler.fit_transform(y.reshape(-1, 1)).flatten()

# === FILTER: only use training data with true force ≤ 3.0 N ===
filtered_X_img, filtered_X_g2, filtered_y = [], [], []

for img, g2_val, force_val in zip(X_img, X_g2_scaled, y_scaled):
    force_actual = force_scaler.inverse_transform([[force_val]])[0][0]
    if force_actual <= 2.0:
        filtered_X_img.append(img)
        filtered_X_g2.append(g2_val)
        filtered_y.append(force_val)

filtered_X_img = np.array(filtered_X_img)
filtered_X_g2 = np.array(filtered_X_g2)
filtered_y = np.array(filtered_y)

# === TRAIN/TEST SPLIT ===
X_img_train, X_img_test, X_g2_train, X_g2_test, y_train, y_test = train_test_split(
    filtered_X_img, filtered_X_g2, filtered_y, test_size=0.2, random_state=0
)

# === MODEL DEFINITION ===
input_img = Input(shape=(32, 32, 1))
x = Conv2D(16, (3, 3), activation='relu')(input_img)
x = MaxPooling2D()(x)
x = Conv2D(32, (3, 3), activation='relu')(x)
x = MaxPooling2D()(x)
x = Conv2D(64, (3, 3), activation='relu')(x)
x = GlobalAveragePooling2D()(x)
f_img = x

input_g2 = Input(shape=(1,))
g = Dense(16, activation='relu')(input_g2)
f_g2 = Dense(16, activation='relu')(g)

concat = Concatenate()([f_img, f_g2])
out = Dense(64, activation='relu')(concat)
pred = Dense(1, activation='relu')(out)  # ReLU to enforce non-negative

model = Model(inputs=[input_img, input_g2], outputs=pred)
model.compile(optimizer=Adam(1e-3), loss='mse', metrics=['mae'])

# === TRAIN ===
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

callbacks = [
    EarlyStopping(monitor="val_loss", patience=50, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1),
    ModelCheckpoint("best_hybrid_cnn_g2_model_hi2_both_2n.h5", monitor="val_loss", save_best_only=True)
]

history = model.fit(
    [X_img_train, X_g2_train], y_train,
    validation_data=([X_img_test, X_g2_test], y_test),
    epochs=200,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)


# === PLOT TRAINING VS VALIDATION LOSS ===
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('Training vs Validation Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
# === PREDICT ON TEST SET AND INVERSE TRANSFORM ===
y_pred_scaled = model.predict([X_img_test, X_g2_test]).flatten()
y_pred = force_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
y_true = force_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
g2_vals = g2_scaler.inverse_transform(X_g2_test).flatten()
errors = np.abs(y_true - y_pred)

# === CREATE RESULTS TABLE ===
results_df = pd.DataFrame({
    "G² Value": g2_vals,
    "True Force": y_true,
    "Predicted Force": y_pred,
    "Absolute Error": errors
}).sort_values("G² Value").reset_index(drop=True)
print()
results_df.to_csv("hybrid_cnn_g2_results_hi2_both.csv", index=False)
# Print side-by-side view
print("\n{:<12s} {:<12s} {:<16s} {:<15s}".format("G² Value", "True", "Predicted", "Abs Error"))
for i in range(min(20, len(results_df))):
    row = results_df.iloc[i]
    print(f"{row['G² Value']:<12.1f} {row['True Force']:<12.2f} {row['Predicted Force']:<16.2f} {row['Absolute Error']:<15.2f}")


from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

print(f"MAE:  {mae:.4f} N")
print(f"MSE:  {mse:.4f}")
print(f"RMSE: {rmse:.4f} N")
print(f"R²:   {r2:.4f}")

bin_edges = np.arange(0, 5, 1)  # bins: [0, 1), [1, 2), ..., [4, 5)
bin_labels = [f"{int(low)}–{int(high)} N" for low, high in zip(bin_edges[:-1], bin_edges[1:])]

# Bin assignments for each sample
bin_indices = np.digitize(y_true, bins=bin_edges, right=False) - 1

# Collect MAE in each bin
results = []
for i, label in enumerate(bin_labels):
    mask = bin_indices == i
    if np.any(mask):
        mae = mean_absolute_error(y_true[mask], y_pred[mask])
        results.append((label, len(y_true[mask]), round(mae, 4)))
    else:
        results.append((label, 0, None))  # No data in this bin

# Convert to DataFrame for clarity
mae_df = pd.DataFrame(results, columns=["Force Bin", "Samples", "MAE (N)"])
print(mae_df)

# === PLOT: G² vs Force ===
plt.figure(figsize=(12, 5))

plt.subplot(1, 1, 1)
plt.scatter(g2_vals, y_true, color='red', label='True', alpha=0.6)
plt.scatter(g2_vals, y_pred, color='blue', label='Predicted', alpha=0.6)
plt.xlabel("G² Value")
plt.ylabel("Force (N)")
plt.legend()
plt.title("True vs Predicted Force (by G²)")
plt.grid(True)

plt.tight_layout()
plt.show()


# === PLOT RESULTS ===
plt.figure(figsize=(12, 5))

# True vs Predicted Scatter
plt.subplot(1, 2, 1)
plt.scatter(y_true, y_pred, color='blue', alpha=0.6)
plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
plt.xlabel("True Force (N)")
plt.ylabel("Predicted Force (N)")
plt.title("True vs Predicted Force (Image-Only)")
plt.grid(True)

# Error Histogram
plt.subplot(1, 2, 2)
errors = np.abs(y_true - y_pred)
plt.hist(errors, bins=20, color='orange', edgecolor='black')
plt.xlabel("Absolute Error (N)")
plt.ylabel("Frequency")
plt.title("Prediction Error Distribution")
plt.grid(True)

plt.tight_layout()
plt.show()

# === SAVE MODEL ===
# model.save("image_only_force_model.h5")
# print("✅ Model saved as 'image_only_force_model.h5'")


# === SAVE MODEL ===
model.save("hybrid_cnn_g2_model_hi2_both_2n.h5")
print("\n✅ Model saved as 'hybrid_cnn_g2_model_hi2_both_2n.h5'")

import joblib

joblib.dump(g2_scaler, "g2_scaler_hi2_both_2n.pkl")
joblib.dump(force_scaler, "force_scaler_hi2_both_2n.pkl")