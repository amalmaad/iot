# =========================
# Option A — Hyperband (tuning avancé)
# - Espace de recherche plus riche (BN, L2, GAP vs Flatten, + blocs)
# - Hyperband explore beaucoup de combinaisons efficacement
# =========================

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import keras_tuner as kt

import matplotlib.pyplot as plt


# =========================
# 0️⃣ (Optionnel) Reproductibilité
# =========================
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# =========================
# 1️⃣ CHARGEMENT DES DONNÉES
# =========================
X = np.load("X_cnn.npy")
y = np.load("y_cnn.npy")

classes = np.unique(y)
num_classes = len(classes)

# ⚠️ Vérification importante : labels attendus 0..K-1 pour sparse_categorical_crossentropy
print("Unique y:", classes)
print("num_classes:", num_classes)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)

print("Train distribution:", dict(zip(*np.unique(y_train, return_counts=True))))
print("Test  distribution:", dict(zip(*np.unique(y_test,  return_counts=True))))


# =========================
# 2️⃣ CLASS WEIGHTS
# =========================
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)
class_weight_dict = {int(c): float(w) for c, w in zip(classes, class_weights)}
print("Class weights :", class_weight_dict)


# =========================
# 3️⃣ FONCTION DE CONSTRUCTION DU MODÈLE (search space riche)
# =========================
def build_model(hp: kt.HyperParameters):
    input_shape = X_train.shape[1:]

    model = models.Sequential()
    model.add(layers.Input(shape=input_shape))

    # Profondeur
    n_blocks = hp.Int("n_blocks", min_value=2, max_value=4, step=1)

    # Régularisation
    use_bn = hp.Boolean("use_bn")

    l2_val = hp.Choice("l2", values=[0.0, 1e-5, 1e-4, 5e-4])
    reg = regularizers.l2(l2_val) if l2_val > 0 else None

    # Bloc 1
    filters_1 = hp.Int("filters_1", min_value=32, max_value=192, step=32)
    kernel_1 = hp.Choice("kernel_1", values=[3, 5, 7])

    model.add(layers.Conv1D(filters_1, kernel_1, padding="same", kernel_regularizer=reg))
    if use_bn:
        model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling1D(2))

    # Blocs supplémentaires
    for i in range(2, n_blocks + 1):
        filters_i = hp.Int(f"filters_{i}", min_value=64, max_value=256, step=64)
        kernel_i = hp.Choice(f"kernel_{i}", values=[3, 5])
        model.add(layers.Conv1D(filters_i, kernel_i, padding="same", kernel_regularizer=reg))
        if use_bn:
            model.add(layers.BatchNormalization())
        model.add(layers.Activation("relu"))
        model.add(layers.MaxPooling1D(2))

    # Pooling: Flatten vs GlobalAveragePooling1D
    pooling = hp.Choice("pooling", values=["flatten", "gap"])
    if pooling == "gap":
        model.add(layers.GlobalAveragePooling1D())
    else:
        model.add(layers.Flatten())

    # Dense
    dense_units = hp.Int("dense_units", min_value=64, max_value=512, step=64)
    model.add(layers.Dense(dense_units, activation="relu", kernel_regularizer=reg))

    # Dropout (forcé > 0 pour lutter contre overfit)
    dropout = hp.Float("dropout", min_value=0.1, max_value=0.6, step=0.1)
    model.add(layers.Dropout(dropout))

    # Sortie
    model.add(layers.Dense(num_classes, activation="softmax"))

    # LR
    lr = hp.Choice("lr", values=[1e-4, 3e-4, 1e-3])
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# =========================
# 4️⃣ DÉFINITION DU TUNER — Hyperband
# =========================
tuner = kt.Hyperband(
    build_model,
    objective="val_accuracy",
    max_epochs=50,       # augmente si tu as plus de temps
    factor=3,
    directory="tuner_logs",
    project_name="cnn_fault_hyperband",
    overwrite=True
)

callbacks = [
    EarlyStopping(monitor="val_accuracy", mode="max", patience=8, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)
]

# =========================
# 5️⃣ LANCER LE TUNING
# =========================
tuner.search(
    X_train, y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=64,
    class_weight=class_weight_dict,
    callbacks=callbacks,
    verbose=1
)

# =========================
# 6️⃣ RÉCUPÉRER LE MEILLEUR MODÈLE
# =========================
best_hp = tuner.get_best_hyperparameters(1)[0]
print("\nMeilleurs hyperparamètres trouvés :")
for hp_name in best_hp.values.keys():
    print(f" - {hp_name}: {best_hp.get(hp_name)}")

best_model = tuner.hypermodel.build(best_hp)

# (Optionnel mais conseillé) Ré-entrainer proprement le meilleur modèle
history = best_model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=80,  # tu peux laisser plus longtemps, EarlyStopping gère
    batch_size=64,
    class_weight=class_weight_dict,
    callbacks=callbacks,
    verbose=1
)

# =========================
# 7️⃣ ÉVALUATION SUR TEST
# =========================
test_loss, test_acc = best_model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest accuracy (best model) : {test_acc:.4f}")

y_pred = np.argmax(best_model.predict(X_test), axis=1)

cm = confusion_matrix(y_test, y_pred)
print("\nMatrice de confusion :\n", cm)
print("\nClassification report :")
print(classification_report(y_test, y_pred, digits=4))

# =========================
# 8️⃣ COURBES
# =========================
plt.figure()
plt.plot(history.history["accuracy"], label="Train acc")
plt.plot(history.history["val_accuracy"], label="Val acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Accuracy - Best tuned model (Hyperband)")
plt.grid(True)
plt.show()

plt.figure()
plt.plot(history.history["loss"], label="Train loss")
plt.plot(history.history["val_loss"], label="Val loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Loss - Best tuned model (Hyperband)")
plt.grid(True)
plt.show()

# =========================
# 9️⃣ SAUVEGARDE
# =========================
best_model.save("cnn_fault_hyperband_best.keras")
print("\nModèle sauvegardé sous : cnn_fault_hyperband_best.keras")
