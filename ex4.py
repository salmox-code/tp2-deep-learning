# =============================================================
# TP N°1 – MLP | Exercice 04 : Boston Housing
# Université Abdelmalek Essaâdi – ENSA Al Hoceima
# Filière : Transformation Digitale et Intelligence Artificielle
# Étudiante : Salma Nechda
# Professeur : Pr. Mohamed CHERRADI
# =============================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

# ── 1. Chargement du dataset Boston Housing ────────────────────
(X_train_raw, y_train), (X_test_raw, y_test) = \
    keras.datasets.boston_housing.load_data()
# X_train : (404, 13) | X_test : (102, 13)
# y : prix médian des maisons en milliers de dollars (valeur continue)

print(f"Train : X={X_train_raw.shape}, y={y_train.shape}")
print(f"Test  : X={X_test_raw.shape},  y={y_test.shape}")
print(f"Prix  : min={y_train.min():.1f}k$, max={y_train.max():.1f}k$, "
      f"moyenne={y_train.mean():.1f}k$")

# ── 2. Normalisation (StandardScaler) ──────────────────────────
# Les 13 features ont des échelles très différentes
# Keras a déjà séparé train/test → pas de data leakage
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test  = scaler.transform(X_test_raw)

# ── 3. Construction du modèle MLP (régression) ─────────────────
model = keras.Sequential([
    layers.Dense(64, activation="relu", input_shape=(13,)),
    layers.Dense(32, activation="relu"),
    layers.Dense(1),  # sortie linéaire — régression, pas d'activation
])

model.summary()

# ── 4. Compilation pour régression ─────────────────────────────
model.compile(
    optimizer="adam",
    loss="mean_squared_error",
    metrics=["root_mean_squared_error"]
)

# ── 5. Entraînement ────────────────────────────────────────────
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# ── 6. Évaluation sur le jeu de test ───────────────────────────
test_mse, test_rmse = model.evaluate(X_test, y_test, verbose=0)
print(f"\nRésultats sur le jeu de test :")
print(f"  MSE  : {test_mse:.4f}")
print(f"  RMSE : {test_rmse:.4f} k$ (erreur moyenne ≈ ±{test_rmse*1000:.0f}$)")

# ── 7. Visualisation ───────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Courbe de perte
axes[0].plot(history.history["loss"],     label="Entraînement")
axes[0].plot(history.history["val_loss"], label="Validation")
axes[0].set_title("MSE Loss – Boston Housing")
axes[0].set_xlabel("Époque")
axes[0].set_ylabel("MSE")
axes[0].legend()
axes[0].grid(True)

# Prédictions vs Valeurs réelles
y_pred = model.predict(X_test).ravel()
axes[1].scatter(y_test, y_pred, alpha=0.6, color="steelblue", label="Prédictions")
axes[1].plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()], "r--", label="Prédiction parfaite")
axes[1].set_title("Prédictions vs Valeurs réelles")
axes[1].set_xlabel("Prix réel (k$)")
axes[1].set_ylabel("Prix prédit (k$)")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("courbes_boston.png", dpi=150)
plt.show()