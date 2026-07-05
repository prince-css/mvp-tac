# ============================================================
# Image-only Force Regression with Reference Subtraction
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense, Activation
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

import joblib

# =========================
# CONFIG
# =========================
CSV_PATH = "./results_from_cropped5/g2_force.csv"
IMAGE_DIR = "./all_images_flat3/"
REFERENCE_IMAGE_PATH = "./all_images_flat3/cylinder_2mm_cylinder1_0p0n_circle__7661450434.png"   # <-- SET THIS
FORCE_THRESHOLD = 3.0

IMG_SIZE = (32, 32)

# =========================
# LOAD REFERENCE IMAGE
# =========================
ref_img = load_img(REFERENCE_IMAGE_PATH, color_mode="grayscale", target_size=IMG_SIZE)
ref_img = img_to_array(ref_img).astype(np.float32) / 255.0

# Optional: normalize reference
ref_img = (ref_img - ref_img.mean()) / (ref_img.std() + 1e-6)

print("Reference image loaded.")

# =========================
# LOAD AND FILTER DATA
# =========================
df = pd.read_csv(CSV_PATH)

X_img, y = [], []
missing = 0

for _, row in df.iterrows():
    img_path = os.path.join(IMAGE_DIR, str(row["filename"]))
    force_val = float(row["force_n"])

    if not os.path.exists(img_path):
        missing += 1
        continue

    if force_val > FORCE_THRESHOLD:
        continue

    # Load image
    img = load_img(img_path, color_mode="grayscale", target_size=IMG_SIZE)
    img_array = img_to_array(img).astype(np.float32) / 255.0

    # =========================
    # SUBTRACT REFERENCE
    # =========================
    img_sub = img_array - ref_img

    # Normalize each difference image (important)
    img_sub = (img_sub - img_sub.mean()) / (img_sub.std() + 1e-6)

    X_img.append(img_sub)
    y.append(force_val)

X_img = np.array(X_img, dtype=np.float32)
y = np.array(y, dtype=np.float32)

print("Loaded samples:", len(y))
print("Missing images:", missing)

# =========================
# NORMALIZE FORCE
# =========================
scaler_y = MinMaxScaler()
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

# =========================
# SPLIT DATA
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_img, y_scaled, test_size=0.2, random_state=42
)

# =========================
# CNN MODEL
# =========================
input_img = Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 1))
x = Conv2D(16, (3, 3), activation='relu')(input_img)
x = MaxPooling2D()(x)
x = Conv2D(32, (3, 3), activation='relu')(x)
x = MaxPooling2D()(x)
x = Conv2D(64, (3, 3), activation='relu')(x)
x = GlobalAveragePooling2D()(x)
x = Dense(64, activation='relu')(x)
x = Dense(1)(x)

pred = Activation("softplus")(x)  # smoother than ReLU

model = Model(inputs=input_img, outputs=pred)
model.compile(optimizer=Adam(3e-4), loss='mse', metrics=['mae'])

model.summary()

# =========================
# CALLBACKS
# =========================
callbacks = [
    EarlyStopping(monitor="val_loss", patience=40, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-6, verbose=1),
    ModelCheckpoint("best_image_only_refsub_ck.h5", monitor="val_loss", save_best_only=True)
]

# =========================
# TRAIN
# =========================
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=200,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# =========================
# EVALUATE
# =========================
y_pred_scaled = model.predict(X_test).flatten()
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
y_true = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

print("\nPerformance with Reference Subtraction:")
print(f"MAE:  {mae:.4f} N")
print(f"RMSE: {rmse:.4f} N")
print(f"R²:   {r2:.4f}")


# === PLOT RESULTS ===
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(y_true, y_pred, color='blue', alpha=0.6)
plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
plt.xlabel("True Force (N)")
plt.ylabel("Predicted Force (N)")
plt.title("True vs Predicted Force (Image-Only)")
plt.grid(True)

plt.subplot(1, 2, 2)
errors = np.abs(y_true - y_pred)
plt.hist(errors, bins=20, color='orange', edgecolor='black')
plt.xlabel("Absolute Error (N)")
plt.ylabel("Frequency")
plt.title("Prediction Error Distribution")
plt.grid(True)

plt.tight_layout()
plt.show()

# =========================
# SAVE
# =========================
model.save("image_only_force_model_refsub.h5")
joblib.dump(scaler_y, "force_scaler_refsub.pkl")

print("✅ Model + scaler saved.")