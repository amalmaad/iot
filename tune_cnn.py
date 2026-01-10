import os
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import keras_tuner as kt

import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# CONFIGURATION & REPRODUCTIBILITÉ
# =========================
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# (optionnel) pour mieux figer l'aléatoire (TF>=2.9)
try:
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass

# Configuration GPU (si disponible)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# =========================
# 1️⃣ CHARGEMENT ET PREPROCESSING DES DONNÉES
# =========================
print("Chargement des données...")
X = np.load("X_cnn.npy")  # attendu: (N, T, C)
y = np.load("y_cnn.npy")  # labels

# Assurer types
X = X.astype(np.float32)
y = y.astype(np.int32)

classes = np.unique(y)
num_classes = len(classes)

print(f"Shape X: {X.shape}")
print(f"Shape y: {y.shape}")
print(f"Unique labels: {classes}")
print(f"Number of classes: {num_classes}")

unique, counts = np.unique(y, return_counts=True)
for cls, cnt in zip(unique, counts):
    print(f"  Classe {cls}: {cnt} samples ({cnt/len(y)*100:.1f}%)")

# Split stratifié Train/Test (fixe)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)

# Normalisation (fit sur train, transform sur train/test)
print("\nNormalisation des données...")
scaler = StandardScaler()

X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat = X_test.reshape(X_test.shape[0], -1)

X_train_flat = scaler.fit_transform(X_train_flat)
X_test_flat = scaler.transform(X_test_flat)

X_train = X_train_flat.reshape(X_train.shape).astype(np.float32)
X_test = X_test_flat.reshape(X_test.shape).astype(np.float32)

print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
print(f"Train distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}")
print(f"Test  distribution: {dict(zip(*np.unique(y_test, return_counts=True)))}")

# =========================
# 2️⃣ CLASS WEIGHTS
# =========================
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)
class_weight_dict = {int(c): float(w) for c, w in zip(classes, class_weights)}
print(f"\nClass weights: {class_weight_dict}")

# =========================
# 3️⃣ SPLIT FIXE TRAIN / VAL (IMPORTANT)
# =========================
print("\nCréation d'un split FIXE train/val (val stable)...")
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
train_idx, val_idx = next(sss.split(X_train, y_train))

X_tr, y_tr = X_train[train_idx], y_train[train_idx]
X_val, y_val = X_train[val_idx], y_train[val_idx]

print("✅ Fixed split:")
print("Train:", X_tr.shape, "Val:", X_val.shape)
print("Train dist:", dict(zip(*np.unique(y_tr, return_counts=True))))
print("Val   dist:", dict(zip(*np.unique(y_val, return_counts=True))))

# =========================
# 4️⃣ AUGMENTATION (train uniquement) via tf.data
#    => évite de gonfler X_train en mémoire et ne touche PAS la val
# =========================
def augment_signal(x, y_):
    # x: (T, C)
    # bruit
    noise = tf.random.normal(tf.shape(x), mean=0.0, stddev=0.01, seed=SEED)
    x_noisy = x + noise

    # scaling
    scale = tf.random.uniform([1, 1], minval=0.95, maxval=1.05, seed=SEED)
    x_scaled = x_noisy * scale
    return x_scaled, y_

BATCH_SIZE = 32

train_ds = tf.data.Dataset.from_tensor_slices((X_tr, y_tr))
val_ds   = tf.data.Dataset.from_tensor_slices((X_val, y_val))

train_ds = train_ds.shuffle(2048, seed=SEED, reshuffle_each_iteration=True)
train_ds = train_ds.map(augment_signal, num_parallel_calls=tf.data.AUTOTUNE)
train_ds = train_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# PAS d'augmentation sur val
val_ds = val_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# =========================
# 5️⃣ ARCHITECTURE OPTIMISÉE
# =========================
def build_optimized_model(hp: kt.HyperParameters):
    input_shape = X_train.shape[1:]  # (T, C)

    model = models.Sequential()
    model.add(layers.Input(shape=input_shape))

    n_blocks = hp.Int("n_blocks", min_value=2, max_value=3, step=1)
    use_bn = hp.Boolean("use_bn", default=True)

    l2_val = hp.Choice("l2", values=[1e-5, 1e-4, 5e-4])
    reg = regularizers.l2(l2_val)

    filters = hp.Choice("initial_filters", values=[32, 64])
    kernel_size = hp.Choice("kernel_size", values=[3, 5])

    for i in range(n_blocks):
        current_filters = min(filters * (2 ** i), 256)

        model.add(layers.Conv1D(
            current_filters,
            kernel_size,
            padding="same",
            kernel_regularizer=reg
        ))

        if use_bn:
            model.add(layers.BatchNormalization())

        model.add(layers.Activation("relu"))
        model.add(layers.MaxPooling1D(2))

        dropout_conv = hp.Float(f"dropout_conv_{i}", min_value=0.1, max_value=0.3, step=0.1)
        model.add(layers.Dropout(dropout_conv))

    model.add(layers.GlobalAveragePooling1D())

    dense_units = hp.Choice("dense_units", values=[128, 256, 512])
    model.add(layers.Dense(dense_units, activation="relu", kernel_regularizer=reg))

    dropout_dense = hp.Float("dropout_dense", min_value=0.3, max_value=0.6, step=0.1)
    model.add(layers.Dropout(dropout_dense))

    model.add(layers.Dense(num_classes, activation="softmax"))

    lr = hp.Choice("lr", values=[5e-5, 1e-4, 3e-4])
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# =========================
# 6️⃣ CALLBACKS
# =========================
callbacks = [
    EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    ),
    ModelCheckpoint(
        "best_model_checkpoint.keras",
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1
    )
]

# =========================
# 7️⃣ TUNING AVEC HYPERBAND (val stable)
# =========================
print("\n" + "="*60)
print("DÉMARRAGE DU TUNING")
print("="*60)

tuner = kt.Hyperband(
    build_optimized_model,
    objective="val_accuracy",
    max_epochs=40,
    factor=3,
    hyperband_iterations=2,
    directory="tuner_logs_optimized",
    project_name="cnn_fault_optimized",
    overwrite=True,
    seed=SEED
)

tuner.search_space_summary()

tuner.search(
    train_ds,
    validation_data=val_ds,
    epochs=40,
    class_weight=class_weight_dict,
    callbacks=callbacks,
    verbose=1
)

# =========================
# 8️⃣ MEILLEUR MODÈLE + RÉENTRAÎNEMENT (toujours val stable)
# =========================
print("\n" + "="*60)
print("MEILLEURS HYPERPARAMÈTRES")
print("="*60)

best_hp = tuner.get_best_hyperparameters(1)[0]
for hp_name in best_hp.values.keys():
    print(f"  {hp_name}: {best_hp.get(hp_name)}")

best_model = tuner.hypermodel.build(best_hp)

print("\n" + "="*60)
print("RÉENTRAÎNEMENT DU MEILLEUR MODÈLE")
print("="*60)

history = best_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=120,
    class_weight=class_weight_dict,
    callbacks=callbacks,
    verbose=1
)

# =========================
# 9️⃣ ÉVALUATION FINALE (TEST)
# =========================
print("\n" + "="*60)
print("ÉVALUATION SUR TEST SET")
print("="*60)

test_loss, test_acc = best_model.evaluate(X_test, y_test, verbose=0)
print(f"\n✅ Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"✅ Test Loss: {test_loss:.4f}")

y_pred = np.argmax(best_model.predict(X_test, verbose=0), axis=1)

cm = confusion_matrix(y_test, y_pred)
print("\nMatrice de Confusion:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))

# =========================
# 🔟 VISUALISATIONS
# =========================
print("\nGénération des visualisations...")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].plot(history.history["accuracy"], label="Train Accuracy", linewidth=2)
axes[0].plot(history.history["val_accuracy"], label="Val Accuracy", linewidth=2)
axes[0].set_xlabel("Epoch", fontsize=12)
axes[0].set_ylabel("Accuracy", fontsize=12)
axes[0].set_title("Accuracy vs Epochs", fontsize=14, fontweight='bold')
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history["loss"], label="Train Loss", linewidth=2)
axes[1].plot(history.history["val_loss"], label="Val Loss", linewidth=2)
axes[1].set_xlabel("Epoch", fontsize=12)
axes[1].set_ylabel("Loss", fontsize=12)
axes[1].set_title("Loss vs Epochs", fontsize=14, fontweight='bold')
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("training_curves.png", dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=classes, yticklabels=classes,
    cbar_kws={'label': 'Count'}
)
plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.show()

class_accuracies = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
plt.figure(figsize=(10, 6))
plt.bar(classes, class_accuracies, edgecolor='black')
plt.xlabel('Class', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('Accuracy per Class', fontsize=14, fontweight='bold')
plt.ylim(0, 1)
plt.grid(True, alpha=0.3, axis='y')
for i, (cls, acc) in enumerate(zip(classes, class_accuracies)):
    plt.text(i, acc + 0.02, f'{acc:.2f}', ha='center', fontsize=10)
plt.tight_layout()
plt.savefig("accuracy_per_class.png", dpi=300, bbox_inches='tight')
plt.show()

# =========================
# 1️⃣1️⃣ SAUVEGARDE
# =========================
print("\n" + "="*60)
print("SAUVEGARDE DU MODÈLE")
print("="*60)

best_model.save("cnn_fault_optimized_final.keras")
print("✅ Modèle sauvegardé: cnn_fault_optimized_final.keras")

import pickle
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("✅ Scaler sauvegardé: scaler.pkl")

print("\n" + "="*60)
print("RÉSUMÉ FINAL")
print("="*60)
print(f"📊 Test Accuracy: {test_acc*100:.2f}%")
print(f"📊 Nombre de paramètres: {best_model.count_params():,}")
print(f"📊 Nombre d'epochs: {len(history.history['accuracy'])}")
print("="*60)
