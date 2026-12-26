import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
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
    X, y = iris.data.astype(float), iris.target.astype("int64")
    Xtr, Xtmp, ytr, ytmp = train_test_split(
        X, y, test_size=.30, random_state=42, stratify=y)
    Xv, Xte, yv, yte = train_test_split(
        Xtmp, ytmp, test_size=.50, random_state=42, stratify=ytmp)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr).astype(float)
    Xv = scaler.transform(Xv).astype(float)
    Xte = scaler.transform(Xte).astype(float)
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


# Local random stream follows the notebook cell order on each rerun.
rng = np.random.RandomState(7)
# ============================================================
# 4. MANUAL NEURAL NETWORK INITIALIZATION
# ============================================================

def initialize_parameters():

    return {
        "W1": rng.randn(4, 16) * np.sqrt(2 / 4),
        "b1": np.zeros((1, 16)),

        "W2": rng.randn(16, 8) * np.sqrt(2 / 16),
        "b2": np.zeros((1, 8)),

        "W3": rng.randn(8, 3) * np.sqrt(2 / 8),
        "b3": np.zeros((1, 3))
    }



# ============================================================
# 5. MANUAL FORWARD PROPAGATION WITH CORRECT DROPOUT
# ============================================================

def manual_forward(X, params, training=False, dropout_rate=0):

    Z1 = X @ params["W1"] + params["b1"]
    A1 = np.maximum(0, Z1)

    mask1 = np.ones_like(A1)

    if training and dropout_rate > 0:
        mask1 = (
            rng.rand(*A1.shape) >= dropout_rate
        ).astype(float) / (1 - dropout_rate)

        A1 = A1 * mask1

    Z2 = A1 @ params["W2"] + params["b2"]
    A2 = np.maximum(0, Z2)

    mask2 = np.ones_like(A2)

    if training and dropout_rate > 0:
        mask2 = (
            rng.rand(*A2.shape) >= dropout_rate
        ).astype(float) / (1 - dropout_rate)

        A2 = A2 * mask2

    Z3 = A2 @ params["W3"] + params["b3"]
    A3 = softmax(Z3)

    cache = {
        "X": X,
        "Z1": Z1,
        "A1": A1,
        "mask1": mask1,
        "Z2": Z2,
        "A2": A2,
        "mask2": mask2,
        "A3": A3
    }

    return A3, cache


# ============================================================
# 6. LOSS AND COST FUNCTIONS
# ============================================================

def cross_entropy(y, probabilities):

    m = len(y)

    return -np.mean(
        np.log(probabilities[np.arange(m), y] + 1e-12)
    )


def manual_cost(
    X, y, params,
    regularization=None,
    strength=0
):

    probabilities, _ = manual_forward(X, params)

    cost = cross_entropy(y, probabilities)

    weights = ["W1", "W2", "W3"]

    if regularization == "L1":

        penalty = sum(
            np.sum(np.abs(params[k])) for k in weights
        )

        cost += strength * penalty / len(X)

    elif regularization == "L2":

        penalty = sum(
            np.sum(params[k] ** 2) for k in weights
        )

        cost += strength * penalty / (2 * len(X))

    return cost



# ============================================================
# 7. BACKPROPAGATION WITH CORRECT DROPOUT GRADIENTS
# ============================================================

def manual_backward(
    y, params, cache,
    learning_rate=0.01,
    regularization=None,
    strength=0,
    dropout_rate=0,
    weight_decay=0
):

    X = cache["X"]
    Z1 = cache["Z1"]
    A1 = cache["A1"]
    mask1 = cache["mask1"]

    Z2 = cache["Z2"]
    A2 = cache["A2"]
    mask2 = cache["mask2"]

    A3 = cache["A3"]

    m = len(X)

    Y = np.eye(3)[y]

    # Output layer
    dZ3 = (A3 - Y) / m

    dW3 = A2.T @ dZ3
    db3 = np.sum(dZ3, axis=0, keepdims=True)

    # Hidden layer 2
    dA2 = dZ3 @ params["W3"].T

    # Apply the same dropout mask used in forward propagation
    dA2 = dA2 * mask2

    dZ2 = dA2 * (Z2 > 0)

    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    # Hidden layer 1
    dA1 = dZ2 @ params["W2"].T

    # Apply the same dropout mask used in forward propagation
    dA1 = dA1 * mask1

    dZ1 = dA1 * (Z1 > 0)

    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    gradients = {
        "W1": dW1,
        "b1": db1,
        "W2": dW2,
        "b2": db2,
        "W3": dW3,
        "b3": db3
    }

    for key in ["W1", "W2", "W3"]:

        if regularization == "L1":
            gradients[key] += (
                strength * np.sign(params[key]) / m
            )

        elif regularization == "L2":
            gradients[key] += (
                strength * params[key] / m
            )

        # Decoupled weight decay
        if weight_decay > 0:
            params[key] *= (1 - learning_rate * weight_decay)

    # Gradient descent update
    for key in params:
        params[key] -= learning_rate * gradients[key]

    return params


# ============================================================
# 8. NUMERICAL GRADIENT CHECK
# ============================================================

def gradient_check():

    rng.seed(7)

    X_small = rng.randn(3, 4)
    y_small = np.array([0, 1, 2])

    params = initialize_parameters()

    probabilities, cache = manual_forward(X_small, params)

    # Check the actual training update on a copy with a unit step.
    copy = {k: v.copy() for k, v in params.items()}
    manual_backward(y_small, copy, cache, learning_rate=1.)
    analytical = params["W1"][0, 0] - copy["W1"][0, 0]

    original = params["W1"][0, 0]
    epsilon = 1e-5

    params["W1"][0, 0] = original + epsilon
    plus = manual_cost(X_small, y_small, params)

    params["W1"][0, 0] = original - epsilon
    minus = manual_cost(X_small, y_small, params)

    params["W1"][0, 0] = original

    numerical = (plus - minus) / (2 * epsilon)

    difference = abs(analytical - numerical) / (
        abs(analytical) + abs(numerical) + 1e-12
    )

    return difference


# ============================================================
# 9. MANUAL TRAINING FUNCTION
# ============================================================

def train_manual(
    X, y, Xv, yv,
    epochs=150,
    learning_rate=0.01,
    regularization=None,
    strength=0,
    dropout_rate=0,
    weight_decay=0,
    patience=None,
    plain_metrics=False
):

    params = initialize_parameters()

    train_losses = []
    val_losses = []

    best_val = float("inf")
    best_params = None
    wait = 0

    for epoch in range(epochs):

        # Training forward pass with dropout
        probabilities, cache = manual_forward(
            X,
            params,
            training=True,
            dropout_rate=dropout_rate
        )

        # Backpropagation and weight update
        params = manual_backward(
            y,
            params,
            cache,
            learning_rate=learning_rate,
            regularization=regularization,
            strength=strength,
            dropout_rate=dropout_rate,
            weight_decay=weight_decay
        )

        # Evaluate without dropout
        train_loss = manual_cost(
            X, y, params, regularization, strength
        )

        val_loss = manual_cost(
            Xv, yv, params, regularization, strength
        )

        if plain_metrics:
            train_loss = manual_cost(X, y, params)
            val_loss = manual_cost(Xv, yv, params)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val:

            best_val = val_loss

            best_params = {
                k: v.copy() for k, v in params.items()
            }

            wait = 0

        else:
            wait += 1

        if patience is not None and wait >= patience:
            break

    if best_params is not None:
        params = best_params

    return params, train_losses, val_losses




def experiments(strength, dropout, epochs):
    # Reset the seed before each trial so only the chosen setting varies.
    diff = gradient_check()
    curves = {}
    for lr in [.001, .01, .1]:
        rng.seed(42)
        _, train, _ = train_manual(X_train, y_train, X_val, y_val,
                                   epochs=100, learning_rate=lr)
        curves[lr] = train
    # Match the original overfitting demonstration's starting point.
    gradient_check()
    for _ in range(3):
        initialize_parameters()
    _, small_train, small_val = train_manual(
        X_train[:15], y_train[:15], X_val, y_val, epochs=epochs, learning_rate=.03)
    configs = [
        ("No Regularization", None, 0, 0, 0),
        ("L1", "L1", strength, 0, 0),
        ("L2", "L2", strength, 0, 0),
        ("Dropout", None, 0, dropout, 0),
        ("Weight Decay", None, 0, 0, strength)
    ]
    train_curves, val_curves = {}, {}
    for name, reg, penalty, rate, decay in configs:
        rng.seed(42)
        _, train_curves[name], val_curves[name] = train_manual(
            X_train, y_train, X_val, y_val, epochs=150, learning_rate=.01,
            regularization=reg, strength=penalty, dropout_rate=rate,
            weight_decay=decay, patience=20, plain_metrics=True)
    return diff, curves, small_train, small_val, train_curves, val_curves


def strength_sweep(method, strength):
    trials = {}
    for coef in sorted({0., .001, .01, strength}):
        rng.seed(42)
        _, _, losses = train_manual(X_train, y_train, X_val, y_val, epochs=150,
            learning_rate=.01, regularization=method, strength=coef, plain_metrics=True)
        trials[coef] = losses
    return trials


def plot_losses(title, curves):
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, values in curves.items():
        ax.plot(values, label=name)
    ax.set(title=title, xlabel="Epoch", ylabel="Loss")
    ax.legend()
    ax.grid(True, alpha=.3)
    st.pyplot(fig)
    plt.close(fig)

def build_model(activation="relu", penalty="L2", strength=.001,
                dropout=.2, lr=.001, hidden1=16, hidden2=8):
    reg = l1(strength) if penalty == "L1" and strength > 0 else (
        l2(strength) if penalty == "L2" and strength > 0 else None)
    model = Sequential([
        Input(shape=(4,)),
        Dense(hidden1, activation=activation.lower(), kernel_regularizer=reg),
        Dense(hidden2, activation=activation.lower()),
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
    n1 = c3.slider("Hidden layer 1 neurons", 2, 16, 16)
    n2 = st.slider("Hidden layer 2 neurons", 2, 12, 8)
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

with t3:
    st.header("Overfitting and Regularization")
    st.subheader("A. Overfitting demonstration")
    st.caption("First 15 training samples • 16 and 8 hidden units • learning rate 0.03")
    epochs = st.slider("Overfitting experiment epochs", 50, 300, 300, 25)
    overfit_plot = st.container()
    st.subheader("B. Regularization comparison")
    strength = st.slider("L1, L2 and weight decay strength", .0001, .02, .001, .0001, format="%.4f")
    dropout = st.slider("Dropout rate", 0., .7, .2, .05, key="manual_dropout")
    st.caption("Manual gradient descent • learning rate 0.01 • up to 150 epochs • patience 20")
    diff, curves, small_train, small_val, tr, va = experiments(strength, dropout, epochs)
    with overfit_plot:
        plot_losses("Overfitting", {"Training": small_train, "Validation": small_val})
        st.caption("Watch for rising validation loss while training loss keeps falling.")
    st.dataframe(pd.DataFrame({"Best validation loss": {k:min(v) for k,v in va.items()}}).round(6).style.format("{:.6f}"))
    st.caption("Same starting weights. L1 and L2 affect the updates. All curves report cross-entropy without penalties.")
    plot_losses("Validation loss", va)
    plot_losses("Training loss", tr)
    st.subheader("C. Choose a penalty strength")
    method = st.radio("Compare strengths for", ["L1", "L2"], horizontal=True)
    st.caption("Same starting weights and 150 epochs. Compare validation cross-entropy without the penalty. The test set stays separate.")
    trials = strength_sweep(method, strength)
    plot_losses("Validation cross-entropy", {f"{method} = {v:g}":values for v,values in trials.items()})
    best = min(trials, key=lambda v: min(trials[v]))
    st.write(f"Lowest validation cross-entropy in this comparison: {min(trials[best]):.6f} at strength {best:g} (0 means no penalty).")

with t2:
    st.write(f"Gradient check for W1[0,0] • relative difference {diff:.3e} • {'Passed' if diff < 1e-5 else 'Failed'}")
    st.caption("All runs start from the same weights. Choosing a reference rate reproduces its curve.")
    chosen = st.number_input("Learning rate for your own run", .0001, .2, .01, .0001, format="%.4f")
    rng.seed(42)
    initial = initialize_parameters()
    prob, cache = manual_forward(X_train, initial)
    sample_loss = -np.log(prob[0, y_train[0]] + 1e-12)
    old = initial["W3"].copy()
    manual_backward(y_train, initial, cache, learning_rate=chosen)
    i, j = np.unravel_index(np.abs(initial["W3"] - old).argmax(), old.shape)
    before, after = old[i, j], initial["W3"][i, j]
    st.write(f"Before training • loss for sample 1 = {sample_loss:.5f} • mean cost for 105 samples = {cross_entropy(y_train, prob):.5f}")
    st.code(f"W3[{i},{j}] after one update = {before:.6f} - {chosen:g} × ({(before-after)/chosen:.6f}) = {after:.6f}")
    rng.seed(42)
    _, custom, _ = train_manual(X_train, y_train, X_val, y_val, epochs=100, learning_rate=chosen)
    st.caption("The custom run always starts from seed 42. Each epoch is one full-batch update.")
    plot_losses("Manual gradient descent", {f"LR = {k}":v for k,v in curves.items()} | {f"Your run = {chosen:g}":custom})
    st.metric(f"Final training cost at LR = {chosen}", f"{custom[-1]:.4f}")

with t4:
    st.header("Iris Classification")
    st.write("Train and evaluate a classifier using training, validation, and separate test data. Early stopping monitors validation loss.")
    st.caption(f"Data split: {len(y_train)} training • {len(y_val)} validation • {len(y_test)} test samples.")
    c1, c2, c3 = st.columns(3)
    class_act = c1.selectbox("Hidden activation", ["ReLU", "Sigmoid", "Tanh"], key="class_act")
    class_penalty = c2.selectbox("Penalty", ["L2", "L1", "None"], key="class_penalty")
    class_strength = c3.number_input( "Penalty strength", 0.0, 0.05, 0.001,  0.001,format="%.4f")
    class_dropout = st.slider("Dropout rate", 0.0, .7, .2, .05, key="class_dropout")
    class_lr = st.select_slider("Classifier learning rate", [.0001, .001, .01], value=.001, key="class_lr")

    settings = (class_act, class_penalty, class_strength, class_dropout, class_lr)
    if st.session_state.get("trained_settings") != settings:
        st.session_state.pop("model", None)
    if st.button("Train and evaluate classifier"):
        with st.spinner("Training classifier..."):
            model, h, loss, acc, pred = fit_model(
                class_act, class_penalty, class_strength,
                class_dropout, class_lr, True)
        st.session_state["model"] = model
        st.session_state["trained_settings"] = settings
        st.session_state["epochs_run"] = len(h.history["loss"])
        st.session_state["history"] = h.history
        st.session_state["loss"] = loss
        st.session_state["accuracy"] = acc
        st.session_state["pred"] = pred
    if "model" in st.session_state:
        st.caption(f"Epochs trained: {st.session_state['epochs_run']}")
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
