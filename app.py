# app.py
import os
import pickle
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(
    page_title="Predictive Maintenance – Industrial Motor",
    layout="wide"
)

MODEL_PATH = "cnn_fault_optimized_final.keras"
SCALER_PATH = "scaler.pkl"

# ✅ NOMS DES CLASSES (maintenance prédictive)
DEFAULT_CLASS_NAMES = [
    "Normal Operation",
    "Bearing Fault",
    "Rotor Imbalance",
    "Misalignment"
]

# ✅ Description (nature du défaut) + recommandations
FAULT_INFO = {
    "Normal Operation": {
        "nature": "Fonctionnement normal du moteur (pas d’anomalie détectée).",
        "symptomes": "Vibrations stables et faibles, pas de signature anormale.",
        "actions": "Aucune action urgente. Continuer la surveillance périodique."
    },
    "Bearing Fault": {
        "nature": "Défaut de roulement (usure, fissure, défaut bille/chemin).",
        "symptomes": "Pics/impulsions répétitives, énergie élevée à certaines fréquences.",
        "actions": "Inspecter le roulement, lubrification, planifier remplacement si confirmé."
    },
    "Rotor Imbalance": {
        "nature": "Déséquilibre du rotor (masse mal répartie / dépôt / défaut équilibrage).",
        "symptomes": "Composante dominante à 1× la vitesse de rotation (vibration régulière).",
        "actions": "Équilibrage dynamique, vérifier dépôts/saleté, contrôler fixation rotor."
    },
    "Misalignment": {
        "nature": "Désalignement (accouplement, arbre, support).",
        "symptomes": "Vibrations plus fortes à 2×/3× la vitesse, échauffement possible.",
        "actions": "Réaligner l’arbre/accouplement, vérifier fondations et contraintes mécaniques."
    },
}

# -----------------------------
# LOADERS (cached)
# -----------------------------
@st.cache_resource
def load_model(model_path: str):
    return tf.keras.models.load_model(model_path)

@st.cache_resource
def load_scaler(scaler_path: str):
    with open(scaler_path, "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_npy(path: str):
    return np.load(path)

# -----------------------------
# PREPROCESS
# -----------------------------
def apply_scaler(x: np.ndarray, scaler) -> np.ndarray:
    """
    x: (T,C) ou (1,T,C) ou (N,T,C)
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x[None, ...]
    n = x.shape[0]
    flat = x.reshape(n, -1)
    flat = scaler.transform(flat)
    return flat.reshape(x.shape).astype(np.float32)

def softmax_to_label(probs: np.ndarray):
    return int(np.argmax(probs)), float(np.max(probs))

# -----------------------------
# UI HEADER
# -----------------------------
st.title("🔧 Predictive Maintenance – Industrial Motor Dashboard")
st.caption("Vibrations + Température • CNN 1D • Edge AI (Raspberry Pi / ESP32)")

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.header("⚙️ Configuration")

class_names_text = st.sidebar.text_input(
    "Noms des classes (séparés par virgule)",
    value=",".join(DEFAULT_CLASS_NAMES),
)

CLASS_NAMES = [c.strip() for c in class_names_text.split(",") if c.strip()]
show_debug = st.sidebar.toggle("Afficher debug", value=False)

st.sidebar.divider()
st.sidebar.subheader("📦 Fichiers requis")
st.sidebar.code(
    f"- {MODEL_PATH}\n- {SCALER_PATH}\n(optionnel) X_cnn.npy, y_cnn.npy",
    language="text"
)

if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    st.error("❌ Modèle ou scaler introuvable. Vérifie que les fichiers sont dans le même dossier que app.py.")
    st.stop()

model = load_model(MODEL_PATH)
scaler = load_scaler(SCALER_PATH)

# -----------------------------
# TABS
# -----------------------------
tab_live, tab_batch, tab_about = st.tabs(
    ["🧪 Live Prediction", "📊 Batch Evaluation", "ℹ️ Projet"]
)

# =========================================================
# TAB 1: LIVE PREDICTION
# =========================================================
with tab_live:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1️⃣ Charger un signal")

        mode = st.radio(
            "Source du signal",
            ["Upload .npy (1 échantillon)", "Utiliser X_cnn.npy (dataset)"],
            horizontal=True
        )

        x_sample = None
        y_true = None

        if mode.startswith("Upload"):
            file = st.file_uploader(
                "Fichier .npy (shape: (T,C) ou (1,T,C))",
                type=["npy"]
            )
            if file:
                arr = np.load(file)
                if arr.ndim == 2:
                    x_sample = arr
                elif arr.ndim == 3 and arr.shape[0] == 1:
                    x_sample = arr[0]
                else:
                    st.error(f"Shape non supportée: {arr.shape}. Attendu (T,C) ou (1,T,C).")
                    st.stop()

        else:
            if os.path.exists("X_cnn.npy") and os.path.exists("y_cnn.npy"):
                X = load_npy("X_cnn.npy").astype(np.float32)
                y = load_npy("y_cnn.npy").astype(np.int32)

                idx = st.number_input("Index échantillon", 0, int(len(X) - 1), 0)
                x_sample = X[int(idx)]
                y_true = int(y[int(idx)])

                if y_true < len(CLASS_NAMES):
                    st.write("True label :", CLASS_NAMES[y_true])
                else:
                    st.write("True label :", y_true)
            else:
                st.warning("X_cnn.npy / y_cnn.npy introuvables. Utilise l’upload.")

        st.divider()
        do_predict = st.button("▶️ Run prediction", disabled=(x_sample is None), type="primary")

    with col2:
        st.subheader("📈 Résultat")

        if x_sample is None:
            st.info("Charge un signal pour prédire.")
        else:
            # Plot signal
            fig = plt.figure(figsize=(8, 3))
            if x_sample.ndim == 1:
                plt.plot(x_sample, label="ch0")
            else:
                for c in range(x_sample.shape[1]):
                    plt.plot(x_sample[:, c], label=f"ch{c}")
            plt.legend()
            plt.title("Signal vibratoire")
            plt.tight_layout()
            st.pyplot(fig)

            if do_predict:
                x_scaled = apply_scaler(x_sample, scaler)      # (1,T,C)
                probs = model.predict(x_scaled, verbose=0)[0]   # (num_classes,)
                pred_idx, conf = softmax_to_label(probs)

                pred_label = CLASS_NAMES[pred_idx] if pred_idx < len(CLASS_NAMES) else f"Class {pred_idx}"

                st.success(f"🧠 **{pred_label}** (confiance: **{conf*100:.2f}%**)")

                # Probabilities chart
                st.write("Probabilités par classe")
                st.bar_chart({(CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"Class {i}"): float(p) for i, p in enumerate(probs)})

                # ✅ Nature du défaut + recommandations
                st.subheader("🧾 Nature du défaut détecté")
                info = FAULT_INFO.get(pred_label)
                if info is not None:
                    st.write(f"**Nature :** {info['nature']}")
                    st.write(f"**Symptômes typiques :** {info['symptomes']}")
                    st.write(f"**Actions recommandées :** {info['actions']}")
                else:
                    st.write("Aucune description disponible pour cette classe.")

                # Compare with true label if available
                if y_true is not None:
                    if pred_idx == y_true:
                        st.info("✅ Prédiction correcte")
                    else:
                        true_label = CLASS_NAMES[y_true] if y_true < len(CLASS_NAMES) else f"Class {y_true}"
                        st.warning(f"❌ Erreur (vrai: {true_label})")

                if show_debug:
                    st.code({"probs": probs.tolist(), "pred_idx": pred_idx, "conf": conf})

# =========================================================
# TAB 2: BATCH EVALUATION
# =========================================================
with tab_batch:
    st.subheader("📊 Évaluation sur le dataset")

    if not (os.path.exists("X_cnn.npy") and os.path.exists("y_cnn.npy")):
        st.warning("❌ X_cnn.npy / y_cnn.npy manquants")
    else:
        X = load_npy("X_cnn.npy").astype(np.float32)
        y = load_npy("y_cnn.npy").astype(np.int32)

        st.write("Dataset:", X.shape, "| Labels:", y.shape)

        frac = st.slider("Fraction du dataset", 0.1, 1.0, 0.3, 0.1)
        n = int(len(X) * frac)

        if st.button("▶️ Run batch evaluation", type="primary"):
            Xs = apply_scaler(X[:n], scaler)
            yp = np.argmax(model.predict(Xs, verbose=0), axis=1)

            acc = float((yp == y[:n]).mean())
            st.success(f"✅ Accuracy: {acc*100:.2f}%")

            cm = confusion_matrix(y[:n], yp)

            fig = plt.figure(figsize=(6, 5))
            sns.heatmap(
                cm, annot=True, fmt="d",
                xticklabels=CLASS_NAMES[:cm.shape[1]],
                yticklabels=CLASS_NAMES[:cm.shape[0]],
                cmap="Blues"
            )
            plt.title("Confusion Matrix")
            plt.xlabel("Predicted")
            plt.ylabel("True")
            plt.tight_layout()
            st.pyplot(fig)

            st.subheader("Classification report")
            try:
                st.code(
                    classification_report(
                        y[:n], yp,
                        target_names=CLASS_NAMES[:len(np.unique(y[:n]))],
                        digits=4
                    ),
                    language="text"
                )
            except Exception:
                st.code(classification_report(y[:n], yp, digits=4), language="text")

# =========================================================
# TAB 3: ABOUT
# =========================================================
with tab_about:
    st.markdown("""
### 🏭 Système de maintenance prédictive pour moteurs industriels

**Objectif**  
Détecter les anomalies avant la défaillance du moteur.

**Capteurs**  
- MPU6050 / MPU9250 (vibrations + température)

**IA embarquée (Edge AI)**  
- Raspberry Pi / ESP32  
- CNN 1D optimisé (TinyML ready)

**Fonctionnalités du dashboard**
- Prédiction temps réel
- Visualisation du signal
- Évaluation batch (confusion matrix + report)
- Explication de la nature du défaut + actions recommandées
""")
