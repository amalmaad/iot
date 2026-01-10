import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import hashlib
import random

# =========================
# 1️⃣ CHARGEMENT
# =========================

X_PATH = "X_cnn_clean.npy"
Y_PATH = "y_cnn_clean.npy"

if not (os.path.exists(X_PATH) and os.path.exists(Y_PATH)):
    raise FileNotFoundError("❌ X_cnn_clean.npy ou y_cnn_clean.npy introuvable.")

print("✅ Chargement du dataset clean...")
X = np.load(X_PATH)   # (N, L, 1)
y = np.load(Y_PATH)   # (N,)

N, L, C = X.shape
print(f"Shape X : {X.shape}")
print(f"Shape y : {y.shape}")

assert N == y.shape[0], "❌ X et y n'ont pas le même nombre d'exemples !"

# =========================
# 2️⃣ CHECK NaN / INF
# =========================

print("\n🧪 Vérification NaN / Inf...")
has_nan = np.isnan(X).any()
has_inf = np.isinf(X).any()

print("NaN dans X :", has_nan)
print("Inf dans X :", has_inf)

if has_nan or has_inf:
    raise ValueError("❌ Il reste des NaN ou Inf dans X_clean, à corriger avant entraînement.")

# =========================
# 3️⃣ STATISTIQUES GLOBALES
# =========================

print("\n📊 STATISTIQUES GLOBALES")

global_min = X.min()
global_max = X.max()
global_mean = X.mean()
global_std = X.std()

print("Min global  :", global_min)
print("Max global  :", global_max)
print("Mean global :", global_mean)
print("Std global  :", global_std)

# =========================
# 4️⃣ STATISTIQUES PAR FENÊTRE
# =========================

print("\n📌 STATISTIQUES PAR FENÊTRE")

# on retire la dimension canal
X_flat = X.reshape(N, L)

means = X_flat.mean(axis=1)
stds = X_flat.std(axis=1)
mins = X_flat.min(axis=1)
maxs = X_flat.max(axis=1)

print("Mean des means :", means.mean(), " | range:", means.min(), "→", means.max())
print("Mean des stds  :", stds.mean(),  " | range:", stds.min(),  "→", stds.max())
print("Mean des mins  :", mins.mean(),   " | min:", mins.min())
print("Mean des maxs  :", maxs.mean(),   " | max:", maxs.max())

# Fenêtres avec std anormale (trop faible / trop forte)
low_std_idx = np.where(stds < 0.3)[0]
high_std_idx = np.where(stds > 3.0)[0]

print(f"\nFenêtres avec std < 0.3 : {len(low_std_idx)}")
print(f"Fenêtres avec std > 3.0 : {len(high_std_idx)}")

# =========================
# 5️⃣ RÉPARTITION DES CLASSES
# =========================

print("\n🏷️ RÉPARTITION DES CLASSES")

class_counts = pd.Series(y).value_counts().sort_index()
print(class_counts)

imbalance_ratio = class_counts.max() / class_counts.min()
print("Ratio de déséquilibre (max/min) :", round(imbalance_ratio, 2))

if imbalance_ratio > 3:
    print("⚠️ Attention : dataset déséquilibré (on corrigera avec class_weight).")
else:
    print("✅ Déséquilibre acceptable.")

# =========================
# 6️⃣ DÉTECTION DE DUPLICATION POTENTIELLE
# =========================

print("\n🧬 Vérification de duplications d'exemples (hashing)...")

hashes = {}
duplicate_count = 0

for i in range(N):
    h = hashlib.sha1(X_flat[i].tobytes()).hexdigest()
    if h in hashes:
        duplicate_count += 1
    else:
        hashes[h] = 1

print("Nombre d'exemples potentiellement dupliqués :", duplicate_count)

# =========================
# 7️⃣ VISUALISATIONS (OPTIONNELLES)
# =========================

print("\n📈 Génération de quelques graphiques...")

# Histogramme des std
plt.figure()

std_min, std_max = float(stds.min()), float(stds.max())
if np.isclose(std_min, std_max, atol=1e-9):
    print(f"⚠️ stds quasi constants (min=max≈{std_min}). Histogramme ignoré.")
    plt.text(0.5, 0.5, f"stds quasi constants ≈ {std_min}\n(normalisation par fenêtre)",
             ha="center", va="center")
    plt.axis("off")
else:
    bins = min(50, max(5, int(np.sqrt(len(stds)))))  # bins adaptatifs
    plt.hist(stds, bins=bins)
    plt.xlabel("Std")
    plt.ylabel("Nombre de fenêtres")
    plt.grid(True)

plt.title("Distribution de l'écart-type par fenêtre")
plt.show()

# Histogramme des amplitudes (min / max)
plt.figure()
plt.hist(mins, bins=50, alpha=0.5, label="mins")
plt.hist(maxs, bins=50, alpha=0.5, label="maxs")
plt.title("Distribution des mins et max par fenêtre")
plt.xlabel("Amplitude")
plt.ylabel("Nombre de fenêtres")
plt.legend()
plt.grid(True)
plt.show()

# Un exemple par classe (aléatoire)
unique_classes = np.unique(y)
for cls in unique_classes:
    idxs = np.where(y == cls)[0]
    if len(idxs) == 0:
        continue
    idx = random.choice(idxs)
    sig = X_flat[idx]

    plt.figure()
    plt.plot(sig)
    plt.title(f"Classe {cls} - Exemple de signal (index {idx})")
    plt.xlabel("Échantillons")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.show()

print("\n✅ Audit terminé. Si aucun message d'erreur n'est affiché, le dataset est prêt pour l'entraînement.")
