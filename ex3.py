# =============================================================
# TP N°1 – MLP | Exercice 03 : Breast Cancer Wisconsin
# Université Abdelmalek Essaâdi – ENSA Al Hoceima
# Filière : Transformation Digitale et Intelligence Artificielle
# Étudiante : Salma Nechda
# Professeur : Pr. Mohamed CHERRADI
# =============================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow import keras
from tensorflow.keras import layers

# ── 1. Chargement du dataset ────────────────────────────────────
data = load_breast_cancer()
X, y = data.data, data.target
# X : (569, 30) | y : (569,) — 0=Bénin, 1=Malin

print(f"Dimensions : X={X.shape}, y={y.shape}")
print(f"Classes    : {data.target_names}")
print(f"Répartition: Bénin={sum(y==0)}, Malin={sum(y==1)}")

# ── 2. Séparation train / test ─────────────────────────────────
# La séparation DOIT se faire AVANT la normalisation
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y       # respecte les proportions des classes
)

# ── 3. Normalisation (StandardScaler) ──────────────────────────
# fit_transform sur train uniquement → transform sur test
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── 4. Construction du modèle MLP ──────────────────────────────
model = keras.Sequential([
    layers.Dense(64, activation="relu", input_shape=(30,)),
    layers.Dense(32, activation="relu"),
    layers.Dense(1,  activation="sigmoid"),  # classification binaire
])

model.summary()

# ── 5. Compilation ─────────────────────────────────────────────
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ── 6. Entraînement ────────────────────────────────────────────
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    verbose=1
)

# ── 7. Évaluation sur le jeu de test ───────────────────────────
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nRésultats sur le jeu de test :")
print(f"  Loss     : {test_loss:.4f}")
print(f"  Accuracy : {test_acc:.4f} ({test_acc*100:.2f}%)")

# ── 8. Rapport de classification ───────────────────────────────
y_pred = (model.predict(X_test) > 0.5).astype(int).ravel()
print("\nMatrice de confusion :")
print(confusion_matrix(y_test, y_pred))
print("\nRapport de classification :")
print(classification_report(y_test, y_pred, target_names=["Bénin", "Malin"]))

# ── 9. Visualisation des courbes ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history["accuracy"], label="Entraînement")
axes[0].set_title("Accuracy – Breast Cancer")
axes[0].set_xlabel("Époque")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(history.history["loss"], label="Entraînement")
axes[1].set_title("Loss – Breast Cancer")
axes[1].set_xlabel("Époque")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("courbes_breast_cancer.png", dpi=150)
plt.show()