import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense, ReLU
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# === CONFIG ===
CSV_PATH = "./results_from_cropped5/g2_force.csv"
IMAGE_DIR = "./all_images_flat3/"
FORCE_THRESHOLD = 3.0

# === LOAD AND FILTER DATA ===
df = pd.read_csv(CSV_PATH)
X_img, y = [], []

for _, row in df.iterrows():
    img_path = os.path.join(IMAGE_DIR, row["filename"])
    force_val = row["force_n"]
    
    if os.path.exists(img_path) and force_val <= FORCE_THRESHOLD:
        img = load_img(img_path, color_mode="grayscale", target_size=(32, 32))
        img_array = img_to_array(img) / 255.0
        X_img.append(img_array)
        y.append(force_val)

X_img = np.array(X_img)
y = np.array(y)

# === NORMALIZE FORCE ===
scaler_y = MinMaxScaler()
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

# === SPLIT DATA ===
X_train, X_test, y_train, y_test = train_test_split(X_img, y_scaled, test_size=0.2, random_state=42)

# === CNN MODEL: IMAGE ONLY ===
input_img = Input(shape=(32, 32, 1))
x = Conv2D(16, (3, 3), activation='relu')(input_img)
x = MaxPooling2D()(x)
x = Conv2D(32, (3, 3), activation='relu')(x)
x = MaxPooling2D()(x)
x = Conv2D(64, (3, 3), activation='relu')(x)
x = GlobalAveragePooling2D()(x)
x = Dense(64, activation='relu')(x)
x = Dense(1)(x)
pred = ReLU()(x)

model = Model(inputs=input_img, outputs=pred)
model.compile(optimizer=Adam(1e-3), loss='mse', metrics=['mae'])

# === CALLBACKS ===
callbacks = [
    EarlyStopping(monitor="val_loss", patience=50, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-6, verbose=1),
    ModelCheckpoint("best_image_only_model_li_ck.h5", monitor="val_loss", save_best_only=True)
]

# === TRAIN ===
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=300,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)
# === EVALUATE ===
y_pred_scaled = model.predict(X_test).flatten()
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
y_true = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

print(f"\nImage-Only Model Performance:")
print(f"MAE:  {mae:.4f} N")
print(f"MSE:  {mse:.4f}")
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

# === SAVE FINAL MODEL ===
model.save("image_only_force_model_hi.h5")
print("✅ Final model saved as 'image_only_force_model_hi.h5'")
import joblib

joblib.dump(scaler_y, "force_scaler_hi.pkl")