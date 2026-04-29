# =============================================================
# TP N°1 – MLP | Exercice 02 : CIFAR-10
# Université Abdelmalek Essaâdi – ENSA Al Hoceima
# Filière : Transformation Digitale et Intelligence Artificielle
# Étudiante : Salma Nechda
# Professeur : Pr. Mohamed CHERRADI
# =============================================================

import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.utils import to_categorical

# ── 1. Chargement du dataset CIFAR-10 ──────────────────────────
(X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()
# X_train : (50000, 32, 32, 3) | y_train : (50000, 1)
# X_test  : (10000, 32, 32, 3) | y_test  : (10000, 1)

# Classes CIFAR-10
class_names = ["avion", "automobile", "oiseau", "chat", "cerf",
               "chien", "grenouille", "cheval", "bateau", "camion"]

# ── 2. Prétraitement ────────────────────────────────────────────
# Aplatissement : 32x32x3 → 3072
X_train = X_train.reshape(50000, 3072)
X_test  = X_test.reshape(10000, 3072)

# Normalisation : valeurs 0-255 → 0-1
X_train = X_train.astype("float32") / 255.0
X_test  = X_test.astype("float32")  / 255.0

# Encodage One-Hot des labels
# y_train a shape (50000,1) → ravel() pour obtenir (50000,)
y_train = to_categorical(y_train.ravel(), num_classes=10)
y_test  = to_categorical(y_test.ravel(),  num_classes=10)

# ── 3. Construction du modèle MLP ──────────────────────────────
model = keras.Sequential([
    layers.Dense(512, activation="relu", input_shape=(3072,)),
    layers.Dense(256, activation="relu"),
    layers.Dense(10,  activation="softmax"),
])

model.summary()

# ── 4. Compilation ─────────────────────────────────────────────
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ── 5. Entraînement ────────────────────────────────────────────
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

# ── 6. Évaluation sur le jeu de test ───────────────────────────
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nRésultats sur le jeu de test :")
print(f"  Loss     : {test_loss:.4f}")
print(f"  Accuracy : {test_acc:.4f} ({test_acc*100:.2f}%)")

# ── 7. Visualisation des courbes d'entraînement ────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history["accuracy"],     label="Entraînement")
axes[0].plot(history.history["val_accuracy"], label="Validation")
axes[0].set_title("Accuracy – CIFAR-10")
axes[0].set_xlabel("Époque")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(history.history["loss"],     label="Entraînement")
axes[1].plot(history.history["val_loss"], label="Validation")
axes[1].set_title("Loss – CIFAR-10")
axes[1].set_xlabel("Époque")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("courbes_cifar10.png", dpi=150)
plt.show()