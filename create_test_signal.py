import numpy as np

# =========================
# CONFIG SIGNAL
# =========================
np.random.seed(42)   # IMPORTANT : reproductible

T = 2048   # longueur temporelle
C = 1      # nombre de canaux (vibration)

# =========================
# SIGNAL NORMAL (healthy motor)
# =========================
# Bruit faible (vibrations normales)
signal = 0.4 * np.random.normal(0, 1, (T, C))

# Légère composante sinusoïdale (rotation moteur)
t = np.linspace(0, 1, T)
signal += 0.3 * np.sin(2 * np.pi * 25 * t).reshape(-1, 1)

# Cast float32 (important pour TensorFlow)
signal = signal.astype(np.float32)

# =========================
# SAVE
# =========================
np.save("test_signal_normal.npy", signal)

print("✅ Fichier créé : test_signal_normal.npy")
print("Shape :", signal.shape)
print("Type  :", signal.dtype)
