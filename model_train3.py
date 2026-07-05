import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense, Concatenate
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.optimizers import Adam

# ============================================================
# GLOBAL COLOR THEME (CONSISTENT ACROSS ALL PLOTS)
# ============================================================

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

# ============================================================
# CONFIG
# ============================================================

CSV_PATH = "./results_from_cropped5/g2_force.csv"
IMAGE_DIR = "./all_images_flat3/"

# ============================================================
# LOAD DATA (RGB VERSION)
# ============================================================

df = pd.read_csv(CSV_PATH)

X_img, X_g2, y = [], [], []

for _, row in df.iterrows():
    img_path = os.path.join(IMAGE_DIR, row["filename"])

    if os.path.exists(img_path):
        img = load_img(img_path, color_mode="rgb", target_size=(32, 32))
        img_array = img_to_array(img).astype(np.float32) / 255.0

        X_img.append(img_array)
        X_g2.append([row["g_square_mean"]])
        y.append(row["force_n"])

X_img = np.array(X_img)
X_g2 = np.array(X_g2)
y = np.array(y)

print("Image shape:", X_img.shape)  # Should be (N,32,32,3)

# ============================================================
# NORMALIZATION
# ============================================================

g2_scaler = MinMaxScaler()
force_scaler = MinMaxScaler()

X_g2_scaled = g2_scaler.fit_transform(X_g2)
y_scaled = force_scaler.fit_transform(y.reshape(-1, 1)).flatten()

# ============================================================
# FILTER FORCE ≤ 2N
# ============================================================

mask = force_scaler.inverse_transform(y_scaled.reshape(-1,1)).flatten() <= 2.0

filtered_X_img = X_img[mask]
filtered_X_g2 = X_g2_scaled[mask]
filtered_y = y_scaled[mask]

# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_img_train, X_img_test, X_g2_train, X_g2_test, y_train, y_test = train_test_split(
    filtered_X_img, filtered_X_g2, filtered_y, test_size=0.2, random_state=0
)

# ============================================================
# MODEL DEFINITION (RGB HYBRID)
# ============================================================

input_img = Input(shape=(32, 32, 3))

x = Conv2D(32, (3, 3), activation='relu')(input_img)
x = MaxPooling2D()(x)
x = Conv2D(64, (3, 3), activation='relu')(x)
x = MaxPooling2D()(x)
x = Conv2D(128, (3, 3), activation='relu')(x)
x = GlobalAveragePooling2D()(x)

f_img = x

input_g2 = Input(shape=(1,))
g = Dense(16, activation='relu')(input_g2)
f_g2 = Dense(16, activation='relu')(g)

concat = Concatenate()([f_img, f_g2])
out = Dense(64, activation='relu')(concat)
pred = Dense(1, activation='relu')(out)

model = Model(inputs=[input_img, input_g2], outputs=pred)
model.compile(optimizer=Adam(3e-4), loss='mse', metrics=['mae'])

model.summary()

# ============================================================
# TRAIN
# ============================================================

callbacks = [
    EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-6, verbose=1),
    ModelCheckpoint("best_hybrid_cnn_g2_model_hi3_both_2n.h5", monitor="val_loss", save_best_only=True)
]

history = model.fit(
    [X_img_train, X_g2_train], y_train,
    validation_data=([X_img_test, X_g2_test], y_test),
    epochs=200,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# ============================================================
# LOSS CURVE
# ============================================================

plt.figure()
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('Training vs Validation Loss')
plt.legend()
plt.show()

# ============================================================
# PREDICTION
# ============================================================

y_pred_scaled = model.predict([X_img_test, X_g2_test]).flatten()
y_pred = force_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
y_true = force_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
g2_vals = g2_scaler.inverse_transform(X_g2_test).flatten()

errors = np.abs(y_true - y_pred)

# ============================================================
# METRICS
# ============================================================

mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

print(f"\nMAE:  {mae:.4f} N")
print(f"RMSE: {rmse:.4f} N")
print(f"R²:   {r2:.4f}")

# ============================================================
# TRUE vs PREDICTED
# ============================================================

plt.figure()
plt.scatter(y_true, y_pred, alpha=0.6)
plt.plot([y_true.min(), y_true.max()],
         [y_true.min(), y_true.max()], linestyle="--")
plt.xlabel("True Force (N)")
plt.ylabel("Predicted Force (N)")
plt.title("True vs Predicted Force")
plt.show()

# ============================================================
# G² vs FORCE
# ============================================================

plt.figure()
plt.scatter(g2_vals, y_true, alpha=0.6, label="True")
plt.scatter(g2_vals, y_pred, alpha=0.6, label="Predicted")
plt.xlabel("G² Value")
plt.ylabel("Force (N)")
plt.title("Force vs G²")
plt.legend()
plt.show()

# ============================================================
# ERROR HISTOGRAM
# ============================================================

plt.figure()
plt.hist(errors, bins=20, edgecolor="black")
plt.xlabel("Absolute Error (N)")
plt.ylabel("Frequency")
plt.title("Prediction Error Distribution")
plt.show()

# ============================================================
# SAVE MODEL + SCALERS
# ============================================================

model.save("hybrid_cnn_g2_model_hi3_both_2n.h5")
print("\n✅ Model saved.")

import joblib
joblib.dump(g2_scaler, "g2_scaler_hi3_both_2n.pkl")
joblib.dump(force_scaler, "force_scaler_hi3_both_2n.pkl")