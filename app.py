import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l1, l2

st.set_page_config(page_title="Neural Networks Project", page_icon="🧠", layout="wide")
st.title("🧠 Neural Networks Project")
st.caption("Forward propagation • Loss and learning rate • Overfitting • Regularization • Classification")

@st.cache_data
def get_data():
    iris = load_iris()
    X, y = iris.data.astype("float32"), iris.target.astype("int64")
    Xtr, Xtmp, ytr, ytmp = train_test_split(
        X, y, test_size=.30, random_state=42, stratify=y)
    Xv, Xte, yv, yte = train_test_split(
        Xtmp, ytmp, test_size=.50, random_state=42, stratify=ytmp)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr).astype("float32")
    Xv = scaler.transform(Xv).astype("float32")
    Xte = scaler.transform(Xte).astype("float32")
    return iris, Xtr, Xv, Xte, ytr, yv, yte, scaler

iris, X_train, X_val, X_test, y_train, y_val, y_test, scaler = get_data()
features, classes = iris.feature_names, iris.target_names

def act(z, name):
    if name == "ReLU":
        return np.maximum(0, z)
    if name == "Sigmoid":
        z = np.clip(z, -40, 40)
        return 1 / (1 + np.exp(-z))
    return np.tanh(z)

def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def forward(values, activation, n1, n2):
    rng = np.random.default_rng(11)
    x = np.asarray(values, dtype=float).reshape(1, -1)
    W1, b1 = rng.normal(0, .25, (x.shape[1], n1)), np.full((1, n1), .1)
    W2, b2 = rng.normal(0, .25, (n1, n2)), np.full((1, n2), .1)
    W3, b3 = rng.normal(0, .25, (n2, 3)), np.zeros((1, 3))
    z1 = x @ W1 + b1
    a1 = act(z1, activation)
    z2 = a1 @ W2 + b2
    a2 = act(z2, activation)
    z3 = a2 @ W3 + b3
    return z1, a1, z2, a2, z3, softmax(z3)

def build_model(activation="relu", penalty="L2", strength=.001,
                dropout=.2, lr=.001, hidden1=16, hidden2=8):
    reg = l1(strength) if penalty == "L1" and strength > 0 else (
        l2(strength) if penalty == "L2" and strength > 0 else None)
    model = Sequential([
        Input(shape=(4,)),
        Dense(hidden1, activation=activation.lower(), kernel_regularizer=reg),
        Dropout(dropout),
        Dense(hidden2, activation=activation.lower(), kernel_regularizer=reg),
        Dropout(dropout),
        Dense(3, activation="softmax")
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"])
    return model

def fit_model(activation, penalty, strength, dropout, lr, early=True,
              epochs=150, hidden1=16, hidden2=8):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    model = build_model(activation, penalty, strength, dropout, lr, hidden1, hidden2)
    callbacks = [EarlyStopping(
        monitor="val_loss", patience=15, restore_best_weights=True)] if early else []
    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val),
        epochs=epochs, batch_size=16, callbacks=callbacks, verbose=0)
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    predictions = np.argmax(model.predict(X_test, verbose=0), axis=1)
    return model, history, loss, accuracy, predictions

t1, t2, t3, t4 = st.tabs([
    "1. Forward Propagation", "2. Learning Rate",
    "3. Overfitting & Regularization", "4. Classification"])

with t1:
    st.header("Forward Propagation")
    st.write("Choose the input size and activation function. The network contains two hidden layers and three output values.")
    c1, c2, c3 = st.columns(3)
    activation = c1.selectbox("Activation function", ["ReLU", "Sigmoid", "Tanh"])
    n_inputs = c2.slider("Number of inputs", 1, 8, 4)
    n1 = c3.slider("Hidden layer 1 neurons", 2, 16, 5)
    n2 = st.slider("Hidden layer 2 neurons", 2, 12, 4)
    vals = []
    cols = st.columns(min(n_inputs, 4))
    for i in range(n_inputs):
        with cols[i % len(cols)]:
            vals.append(st.number_input(f"Input x{i+1}", value=.5, step=.1, key=f"x_{i}"))
    if st.button("Run Forward Propagation"):
        z1, a1, z2, a2, z3, out = forward(vals, activation, n1, n2)
        left, right = st.columns(2)
        with left:
            st.write("Hidden layer 1 — Z1 (weighted inputs)")
            st.dataframe(pd.DataFrame(z1))
            st.write("Hidden layer 1 — A1 (after activation)")
            st.dataframe(pd.DataFrame(a1))
        with right:
            st.write("Hidden layer 2 — Z2 (weighted inputs)")
            st.dataframe(pd.DataFrame(z2))
            st.write("Hidden layer 2 — A2 (after activation)")
            st.dataframe(pd.DataFrame(a2))
        st.write("Output logits")
        st.dataframe(pd.DataFrame(z3, columns=classes))
        st.write("Softmax output probabilities")
        st.dataframe(pd.DataFrame(out, columns=classes))
        st.success(f"Illustrative predicted class: {classes[int(np.argmax(out))]}")
    st.info("This tab demonstrates the forward-propagation calculations with fixed illustrative weights. The trained Iris classifier is in Tab 4.")

with t2:
    st.header("Loss, Cost and Learning Rate")
    st.markdown("""
    - **Loss:** cross-entropy error for one example.
    - **Cost:** average loss over the training dataset.
    - **Backpropagation:** calculates gradients of the cost with respect to weights.
    - **Weight update:** the optimizer uses the gradients and learning rate to update the weights.
    """)
    chosen_lr = st.select_slider(
        "Choose a learning rate to test",
        options=[.0001, .001, .01, .1], value=.01,
        format_func=lambda x: f"{x:g}")
    st.caption("The selected value is used in the selected-rate experiment below. The comparison also runs the three required reference rates.")
    if st.button("Run learning-rate experiments"):
        curves = {}
        with st.spinner("Training models with the selected learning rate and reference rates..."):
            rates = list(dict.fromkeys([.001, .01, .1, chosen_lr]))
            for rate in rates:
                _, h, _, _, _ = fit_model(
                    "ReLU", "None", 0, 0, rate, False, epochs=100)
                curves[f"Learning rate = {rate:g}"] = h.history["loss"]
        fig, ax = plt.subplots(figsize=(9, 4))
        for label, values in curves.items():
            ax.plot(values, label=label)
        ax.set(title="Training Cost vs Epochs", xlabel="Epoch", ylabel="Cross-entropy cost")
        ax.grid(True)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
        st.success(f"Experiment completed using your selected learning rate: {chosen_lr:g}.")
    st.info("The companion Colab notebook contains the NumPy backpropagation implementation and numerical gradient check.")

with t3:
    st.header("Overfitting and Regularization")
    st.subheader("A. Overfitting demonstration")
    st.write("This experiment deliberately trains a larger network on a very small training subset. Overfitting is indicated when training loss keeps decreasing while validation loss stops improving or increases.")
    overfit_epochs = st.slider("Overfitting experiment epochs", 50, 300, 200, 25)
    if st.button("Run overfitting demonstration"):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(7)
        # Deliberately small training subset to make overfitting easier to observe.
        small_X, _, small_y, _ = train_test_split(
            X_train, y_train, train_size=15, random_state=7, stratify=y_train)
        model = build_model("ReLU", "None", 0, 0, .01, hidden1=64, hidden2=32)
        h = model.fit(
            small_X, small_y, validation_data=(X_val, y_val),
            epochs=overfit_epochs, batch_size=5, verbose=0)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(h.history["loss"], label="Training loss")
        ax.plot(h.history["val_loss"], label="Validation loss")
        ax.set(title="Overfitting Demonstration", xlabel="Epoch", ylabel="Loss")
        ax.grid(True)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("If validation loss rises while training loss continues to fall, this is evidence of overfitting. The exact curve depends on the training run.")

    st.divider()
    st.subheader("B. Regularization comparison")
    st.write("Change the penalty strength and dropout rate, then compare training and validation curves.")
    c1, c2 = st.columns(2)
    penalty = c1.selectbox("Penalty method", ["L1", "L2", "None"])
    strength = c1.slider("Penalty strength", .0001, .02, .001, .0001, format="%.4f")
    dropout = c2.slider("Dropout rate", 0.0, .7, .2, .05)
    lr = c2.select_slider("Regularization experiment learning rate", [.0001, .001, .01], value=.001)
    if st.button("Run regularization comparison"):
        configs = [
            ("No Regularization", "None", 0, 0),
            ("L1", "L1", strength, 0),
            ("L2", "L2", strength, 0),
            ("Dropout", "None", 0, dropout),
            ("L2 + Dropout", "L2", strength, dropout)]
        histories, rows = {}, []
        with st.spinner("Training regularization experiments..."):
            for label, p, s, d in configs:
                _, h, loss, acc, _ = fit_model("ReLU", p, s, d, lr, True)
                histories[label] = h
                rows.append({
                    "Method": label,
                    "Best validation loss": min(h.history["val_loss"]),
                    "Test loss": loss,
                    "Test accuracy": acc
                })
        st.dataframe(pd.DataFrame(rows).set_index("Method").style.format({
            "Best validation loss": "{:.4f}",
            "Test loss": "{:.4f}",
            "Test accuracy": "{:.2%}"}))
        fig, ax = plt.subplots(figsize=(9, 4))
        for label, h in histories.items():
            ax.plot(h.history["val_loss"], label=label)
        ax.set(title="Validation Loss Comparison", xlabel="Epoch", ylabel="Validation loss")
        ax.grid(True); ax.legend()
        st.pyplot(fig); plt.close(fig)
        fig, ax = plt.subplots(figsize=(9, 4))
        for label, h in histories.items():
            ax.plot(h.history["loss"], label=label)
        ax.set(title="Training Loss Comparison", xlabel="Epoch", ylabel="Training loss")
        ax.grid(True); ax.legend()
        st.pyplot(fig); plt.close(fig)
        st.success("Comparison completed. Compare validation loss and test accuracy; regularization does not guarantee improvement in every run.")

with t4:
    st.header("Iris Classification")
    st.write("Train and evaluate a classifier using training, validation, and separate test data. Early stopping monitors validation loss.")
    st.caption(f"Data split: {len(y_train)} training • {len(y_val)} validation • {len(y_test)} test samples.")
    c1, c2, c3 = st.columns(3)
    class_act = c1.selectbox("Hidden activation", ["ReLU", "Sigmoid", "Tanh"], key="class_act")
    class_penalty = c2.selectbox("Penalty", ["L2", "L1", "None"], key="class_penalty")
    class_strength = c3.number_input("Penalty strength", 0.0, .05, .001, .001)
    class_dropout = st.slider("Dropout rate", 0.0, .7, .2, .05, key="class_dropout")
    class_lr = st.select_slider("Classifier learning rate", [.0001, .001, .01], value=.001, key="class_lr")
    if st.button("Train and evaluate classifier"):
        with st.spinner("Training classifier..."):
            model, h, loss, acc, pred = fit_model(
                class_act, class_penalty, class_strength,
                class_dropout, class_lr, True)
        st.session_state["model"] = model
        st.session_state["history"] = h.history
        st.session_state["loss"] = loss
        st.session_state["accuracy"] = acc
        st.session_state["pred"] = pred
    if "model" in st.session_state:
        model = st.session_state["model"]
        h = st.session_state["history"]
        pred = st.session_state["pred"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Test accuracy", f'{st.session_state["accuracy"]*100:.2f}%')
        m2.metric("Test loss", f'{st.session_state["loss"]:.4f}')
        m3.metric("Test samples", str(len(y_test)))
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(h["loss"], label="Training loss")
        ax.plot(h["val_loss"], label="Validation loss")
        ax.set(title="Training and Validation Loss", xlabel="Epoch", ylabel="Loss")
        ax.grid(True); ax.legend()
        st.pyplot(fig); plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(h["accuracy"], label="Training accuracy")
        ax.plot(h["val_accuracy"], label="Validation accuracy")
        ax.set(title="Training and Validation Accuracy", xlabel="Epoch", ylabel="Accuracy")
        ax.grid(True); ax.legend()
        st.pyplot(fig); plt.close(fig)
        cm = confusion_matrix(y_test, pred)
        fig, ax = plt.subplots(figsize=(6, 4))
        ConfusionMatrixDisplay(cm, display_labels=classes).plot(
            ax=ax, cmap="Blues", colorbar=False)
        ax.set_title("Test Confusion Matrix")
        st.pyplot(fig); plt.close(fig)
        st.subheader("Predict a new flower")
        defaults = [5.1, 3.5, 1.4, .2]
        cols = st.columns(4)
        values = []
        for i, col in enumerate(cols):
            with col:
                values.append(st.number_input(
                    features[i], 0.0, 10.0, float(defaults[i]), .1,
                    key=f"pred_input_{i}"))
        if st.button("Predict flower"):
            scaled = scaler.transform(np.array(values).reshape(1, 4))
            probs = model.predict(scaled, verbose=0)[0]
            st.success(f"Predicted species: {classes[int(np.argmax(probs))]}")
            st.dataframe(pd.DataFrame({"Species": classes, "Probability": probs}))
    else:
        st.info("Choose settings and click Train and evaluate classifier.")

st.divider()
st.caption("Iris dataset: 150 samples, 4 features, 3 classes. The test set is kept separate from training and validation.")
