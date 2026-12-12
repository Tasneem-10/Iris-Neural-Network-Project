import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2

st.set_page_config(page_title="Iris Neural Network", page_icon="🌸", layout="wide")
st.title("🌸 Iris Neural Network Classifier")
st.write("Interactive demonstration of a neural-network classifier trained on the Iris dataset.")

@st.cache_resource
def train_model():
    data = load_iris()
    X, y = data.data.astype(float), data.target.astype(int)
    Xtr_raw, Xtemp, ytr, ytemp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    Xv_raw, Xte_raw, yv, yte = train_test_split(Xtemp, ytemp, test_size=0.50, random_state=42, stratify=ytemp)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr_raw)
    Xv = scaler.transform(Xv_raw)
    Xte = scaler.transform(Xte_raw)
    tf.keras.utils.set_random_seed(42)
    model = Sequential([
        Input(shape=(4,)),
        Dense(16, activation="relu", kernel_regularizer=l2(0.001)),
        Dense(8, activation="relu"),
        Dropout(0.20),
        Dense(3, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callback = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    history = model.fit(Xtr, ytr, validation_data=(Xv, yv), epochs=200,
                        batch_size=16, callbacks=[callback], verbose=0)
    loss, acc = model.evaluate(Xte, yte, verbose=0)
    pred = np.argmax(model.predict(Xte, verbose=0), axis=1)
    return data, scaler, model, history, loss, acc, yte, pred

data, scaler, model, history, test_loss, test_acc, y_test, y_pred = train_model()
names = data.target_names
c1, c2, c3 = st.columns(3)
c1.metric("Test accuracy", f"{test_acc*100:.1f}%")
c2.metric("Test loss", f"{test_loss:.4f}")
c3.metric("Test examples", str(len(y_test)))

st.subheader("Predict a flower species")
col1, col2 = st.columns([1, 1])
with col1:
    sl = st.slider("Sepal length (cm)", 4.0, 8.0, 5.1, 0.1)
    sw = st.slider("Sepal width (cm)", 2.0, 4.5, 3.5, 0.1)
    pl = st.slider("Petal length (cm)", 1.0, 7.0, 1.4, 0.1)
    pw = st.slider("Petal width (cm)", 0.1, 2.5, 0.2, 0.1)
    if st.button("Predict species", type="primary"):
        x = scaler.transform(np.array([[sl, sw, pl, pw]]))
        p = model.predict(x, verbose=0)[0]
        idx = int(np.argmax(p))
        st.success(f"Prediction: {names[idx].title()}")
        st.write(f"Confidence: {p[idx]*100:.2f}%")
        st.bar_chart({names[i]: float(p[i]) for i in range(3)})
with col2:
    st.markdown("**Input features**")
    st.write("1. Sepal length")
    st.write("2. Sepal width")
    st.write("3. Petal length")
    st.write("4. Petal width")
    st.info("The confidence values are model probabilities, not guarantees.")

st.subheader("Training history")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(history.history["accuracy"], label="Training")
ax[0].plot(history.history["val_accuracy"], label="Validation")
ax[0].set_title("Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend(); ax[0].grid(True)
ax[1].plot(history.history["loss"], label="Training")
ax[1].plot(history.history["val_loss"], label="Validation")
ax[1].set_title("Loss"); ax[1].set_xlabel("Epoch"); ax[1].legend(); ax[1].grid(True)
st.pyplot(fig)

st.subheader("Test confusion matrix")
fig2, ax2 = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=names, cmap="Blues", ax=ax2)
st.pyplot(fig2)

st.caption("Dataset: scikit-learn Iris. The test set is small (23 samples); results may vary with new data.")
