import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense, Concatenate
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.optimizers import Adam

# === PATH CONFIGURATION ===
CSV_PATH = "./results_from_cropped3/g2_force.csv"          # CSV with columns: image_file, g2_value, force_value
IMAGE_DIR = "./all_images_flat/"                # Folder containing 655x655 grayscale images (with _I_jet prefix)

# === LOAD DATA FROM CSV ===
df = pd.read_csv(CSV_PATH)

X_img, X_g2, y = [], [], []

for _, row in df.iterrows():
    original_filename = row["filename"]                  # e.g., trial1.png
    prefixed_filename = original_filename       # e.g., _I_jettrial1.png
    img_path = os.path.join(IMAGE_DIR, prefixed_filename)
    
    if os.path.exists(img_path):
        # Load image as grayscale and resize to 32x32
        img = load_img(img_path, color_mode="grayscale", target_size=(32, 32))
        img_array = img_to_array(img) / 255.0  # Normalize to [0, 1]
        X_img.append(img_array)
        X_g2.append([row["g_square_mean"]])         # Scalar G² value
        y.append(row["force_n"])           # Scalar force ground truth

X_img = np.array(X_img)
X_g2 = np.array(X_g2)
y = np.array(y)

# === SPLIT DATA ===
X_img_train, X_img_test, X_g2_train, X_g2_test, y_train, y_test = train_test_split(
    X_img, X_g2, y, test_size=0.2, random_state=42
)

# === MODEL ARCHITECTURE ===

# CNN branch for image
input_img = Input(shape=(32, 32, 1))
x = Conv2D(16, (3, 3), activation='relu')(input_img)
x = MaxPooling2D()(x)
x = Conv2D(32, (3, 3), activation='relu')(x)
x = MaxPooling2D()(x)
x = Conv2D(64, (3, 3), activation='relu')(x)
x = GlobalAveragePooling2D()(x)
f_img = x  # Output vector from image encoder

# G² scalar branch
input_g2 = Input(shape=(1,))
g = Dense(16, activation='relu')(input_g2)
f_g2 = Dense(16, activation='relu')(g)

# Combine features from both branches
concat = Concatenate()([f_img, f_g2])
out = Dense(64, activation='relu')(concat)
pred = Dense(1)(out)

# Compile model
model = Model(inputs=[input_img, input_g2], outputs=pred)
model.compile(optimizer=Adam(1e-3), loss='mse', metrics=['mae'])

# === TRAINING ===
history = model.fit(
    [X_img_train, X_g2_train], y_train,
    validation_data=([X_img_test, X_g2_test], y_test),
    epochs=50,
    batch_size=16
)

# === PLOT TRAINING CURVES ===
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Training Curve")
plt.legend()
plt.grid(True)
plt.show()
