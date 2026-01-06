import numpy as np
import pandas as pd
import os

# =========================
# 1️⃣ CHARGEMENT DU DATASET
# =========================

X_PATH = "X_cnn.npy"
Y_PATH = "y_cnn.npy"

if not os.path.exists(X_PATH) or not os.path.exists(Y_PATH):
    raise FileNotFoundError("X_cnn.npy ou y_cnn.npy introuvable dans le dossier courant.")

print("✅ Chargement de X et y...")
X = np.load(X_PATH)   # (N, L, 1)
y = np.load(Y_PATH)   # (N,)

print("Shape X :", X.shape)
print("Shape y :", y.shape)

assert X.shape[0] == y.shape[0], "❌ X et y n'ont pas le même nombre d'échantillons !"

N, L, C = X.shape

# =========================
# 2️⃣ NETTOYAGE
# =========================

clean_windows = []
clean_labels = []

n_nan = 0
n_inf = 0
n_flat = 0

for i in range(N):
    sig = X[i].squeeze()  # (L,)

    # NaN / Inf
    if np.isnan(sig).any():
        n_nan += 1
        continue
    if np.isinf(sig).any():
        n_inf += 1
        continue

    # fenêtre plate (écart-type ~ 0)
    std = sig.std()
    if std < 1e-6:
        n_flat += 1
        continue

    # renormalisation propre par fenêtre
    sig = (sig - sig.mean()) / std

    clean_windows.append(sig)
    clean_labels.append(y[i])

X_clean = np.array(clean_windows)           # (N_clean, L)
y_clean = np.array(clean_labels, dtype=int) # (N_clean,)

# remettre la dimension canal
X_clean = X_clean[..., np.newaxis]          # (N_clean, L, 1)

print("\n✅ NETTOYAGE TERMINÉ")
print("Ancien nombre d'échantillons :", N)
print("Nouveau nombre d'échantillons :", X_clean.shape[0])
print("Fenêtres supprimées pour NaN      :", n_nan)
print("Fenêtres supprimées pour Inf      :", n_inf)
print("Fenêtres supprimées signal plat   :", n_flat)

# =========================
# 3️⃣ STATISTIQUES APRÈS NETTOYAGE
# =========================

print("\n📊 STATISTIQUES APRES NETTOYAGE")
print("Min :", X_clean.min())
print("Max :", X_clean.max())
print("Mean :", X_clean.mean())
print("Std  :", X_clean.std())

print("\n🏷️ Répartition des classes après nettoyage :")
print(pd.Series(y_clean).value_counts().sort_index())

print("\nNaN dans X_clean ?", np.isnan(X_clean).any())
print("Inf dans X_clean ?", np.isinf(X_clean).any())

# =========================
# 4️⃣ SAUVEGARDE
# =========================

np.save("X_cnn_clean.npy", X_clean)
np.save("y_cnn_clean.npy", y_clean)

print("\n💾 Sauvegardé sous : X_cnn_clean.npy et y_cnn_clean.npy")
print("✅ Dataset propre prêt pour le CNN.")
