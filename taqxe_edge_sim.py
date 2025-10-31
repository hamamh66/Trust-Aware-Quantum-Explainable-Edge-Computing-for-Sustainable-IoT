# taqxe_edge_sim.py
# Simulation for Section 4: Trust-Aware Quantum-Explainable Edge Computing for Sustainable IoT
# - Synthetic IoT data (non-IID across clients)
# - Federated learning (FedAvg) with semi-clairvoyant thermal scheduling
# - Quantum-inspired REQNN-lite (reflection-equivariant rotations + abs pooling) vs LR baseline
# - XAI via permutation feature importance
# - Lightweight/green ledger overhead model (energy + latency per round)
# - Outputs: plots + CSVs (summary.csv, reqnn_history.csv, lr_history.csv) and PDFs (fig_accuracy.pdf, fig_loss.pdf, fig_importance.pdf)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Callable

# ------------------------------
# Reproducibility
# ------------------------------
rng = np.random.default_rng(42)

# ------------------------------
# Helpers
# ------------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def accuracy(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    return (y_pred == y_true).mean()

def cross_entropy(y_true, y_prob, eps=1e-12):
    y_prob = np.clip(y_prob, eps, 1-eps)
    return -np.mean(y_true*np.log(y_prob) + (1-y_true)*np.log(1-y_prob))

# ------------------------------
# Synthetic Dataset (IoT-like wearables/environment)
# ------------------------------
def make_client_data(n_samples=1200, n_features=10, shift=0.0, label_noise=0.05):
    """
    Creates client data with distribution shift (non-IID) and label noise.
    Features: proxy for sensors (e.g., vitals or machine signals).
    Labels: binary event/normal. Ground-truth is sparse linear.
    """
    X = rng.normal(0+shift, 1.0+0.2*abs(shift), size=(n_samples, n_features))
    w = np.zeros(n_features)
    important_idx = [0, 1, 2, 5]
    w[important_idx] = [2.0, -1.5, 1.2, -1.0]
    logit = X @ w + rng.normal(0, 0.5, size=n_samples)
    p = sigmoid(logit)
    y = (rng.random(n_samples) < p).astype(int)
    flip = rng.random(n_samples) < label_noise
    y[flip] = 1 - y[flip]
    return X, y

# Build 5 non-IID clients
clients = []
shifts = [-1.0, -0.4, 0.0, 0.6, 1.2]
for s in shifts:
    Xc, yc = make_client_data(n_samples=1200, n_features=10, shift=s, label_noise=0.06)
    clients.append((Xc, yc))

# Global test set
X_test, y_test = make_client_data(n_samples=2000, n_features=10, shift=0.15, label_noise=0.06)

# ------------------------------
# REQNN-lite (Quantum-inspired, reflection-equivariant)
# ------------------------------
@dataclass
class REQNNLite:
    """
    Lightweight reflection-equivariant layer:
    - Per-pair 2D rotations (learnable angles theta_k).
    - Reflection pooling via absolute value to enforce sign invariance.
    - Logistic head for binary classification.
    """
    n_features: int
    pairs: List[Tuple[int, int]] = field(default_factory=list)
    theta: np.ndarray = field(default=None)  # rotation angles for feature pairs
    w_head: np.ndarray = field(default=None) # linear head weights
    b_head: float = 0.0

    def __post_init__(self):
        if not self.pairs:
            # Pair consecutive features: (0,1), (2,3), ...
            self.pairs = [(i, i+1) for i in range(0, self.n_features-1, 2)]
        self.theta = rng.normal(0, 0.1, size=len(self.pairs))
        self.w_head = rng.normal(0, 0.1, size=self.n_features)

    def forward(self, X):
        Z = X.copy()
        # Apply 2D rotations per pair
        for k, (i, j) in enumerate(self.pairs):
            c, s = np.cos(self.theta[k]), np.sin(self.theta[k])
            Zi, Zj = Z[:, i].copy(), Z[:, j].copy()
            Z[:, i] = c*Zi - s*Zj
            Z[:, j] = s*Zi + c*Zj
        # Reflection pooling: |Z| makes representation invariant to sign flips
        Z = np.abs(Z)
        logits = Z @ self.w_head + self.b_head
        return sigmoid(logits)

    def params(self):
        return [self.theta, self.w_head, np.array([self.b_head])]

    def set_params(self, params):
        self.theta, self.w_head, b_arr = params
        self.b_head = float(b_arr[0])

# Finite-difference "SGD" for a dependency-light demo
def local_train(model, X, y, epochs=2, lr=0.05, batch_size=64):
    """
    Train REQNNLite using finite-difference gradients (slow but simple).
    """
    n = len(X)
    idx = np.arange(n)
    for ep in range(epochs):
        rng.shuffle(idx)
        for start in range(0, n, batch_size):
            batch = idx[start:start+batch_size]
            Xb, yb = X[batch], y[batch]
            eps = 1e-4
            # grad w_head
            grad_w = np.zeros_like(model.w_head)
            base_w = model.w_head.copy()
            for i in range(len(grad_w)):
                model.w_head[i] += eps
                lp = cross_entropy(yb, model.forward(Xb))
                model.w_head[i] -= 2*eps
                lm = cross_entropy(yb, model.forward(Xb))
                grad_w[i] = (lp - lm)/(2*eps)
                model.w_head[i] = base_w[i]
            # grad b
            base_b = model.b_head
            model.b_head = base_b + eps
            lp = cross_entropy(yb, model.forward(Xb))
            model.b_head = base_b - eps
            lm = cross_entropy(yb, model.forward(Xb))
            grad_b = (lp - lm)/(2*eps)
            model.b_head = base_b
            # grad theta
            grad_theta = np.zeros_like(model.theta)
            base_theta = model.theta.copy()
            for i in range(len(base_theta)):
                model.theta[i] += eps
                lp = cross_entropy(yb, model.forward(Xb))
                model.theta[i] -= 2*eps
                lm = cross_entropy(yb, model.forward(Xb))
                grad_theta[i] = (lp - lm)/(2*eps)
                model.theta[i] = base_theta[i]
            # parameter update
            model.w_head -= lr * grad_w
            model.b_head -= lr * grad_b
            model.theta  -= lr * grad_theta
    return model

# ------------------------------
# Baseline: Logistic Regression (no REQNN/reflection)
# ------------------------------
@dataclass
class LRModel:
    n_features: int
    w: np.ndarray = field(default=None)
    b: float = 0.0
    def __post_init__(self):
        self.w = rng.normal(0, 0.1, size=self.n_features)
    def forward(self, X):
        return sigmoid(X @ self.w + self.b)
    def params(self):
        return [self.w, np.array([self.b])]
    def set_params(self, params):
        self.w, b_arr = params
        self.b = float(b_arr[0])

def local_train_lr(model, X, y, epochs=2, lr=0.05, batch_size=64):
    """
    Train LRModel using finite-difference gradients for demo parity.
    """
    n = len(X)
    idx = np.arange(n)
    for ep in range(epochs):
        rng.shuffle(idx)
        for start in range(0, n, batch_size):
            batch = idx[start:start+batch_size]
            Xb, yb = X[batch], y[batch]
            eps = 1e-4
            # grad w
            grad_w = np.zeros_like(model.w)
            base_w = model.w.copy()
            for i in range(len(grad_w)):
                model.w[i] += eps
                lp = cross_entropy(yb, model.forward(Xb))
                model.w[i] -= 2*eps
                lm = cross_entropy(yb, model.forward(Xb))
                grad_w[i] = (lp - lm)/(2*eps)
                model.w[i] = base_w[i]
            # grad b
            base_b = model.b
            model.b = base_b + eps
            lp = cross_entropy(yb, model.forward(Xb))
            model.b = base_b - eps
            lm = cross_entropy(yb, model.forward(Xb))
            grad_b = (lp - lm)/(2*eps)
            model.b = base_b
            # parameter update
            model.w -= lr * grad_w
            model.b -= lr * grad_b
    return model

# ------------------------------
# Thermal model & federated round (semi-clairvoyant throttle)
# ------------------------------
@dataclass
class ThermalNode:
    """
    Simple RC thermal proxy:
      T_{t+1} = T_amb + (T_t - T_amb)*exp(-dt/tau) + k*power
    where 'power' is proportional to local epochs * batch_ops (a FLOP proxy).
    """
    T: float = 40.0
    T_amb: float = 25.0
    tau: float = 200.0
    k: float = 0.08
    T_max: float = 80.0
    energy: float = 0.0
    def step(self, epochs, batch_ops):
        power = epochs * batch_ops
        dt = 1.0
        self.T = self.T_amb + (self.T - self.T_amb)*np.exp(-dt/self.tau) + self.k*power
        self.energy += power
        return self.T

def federated_round(models: List[Any], train_funcs: List[Callable], data: List[Tuple[np.ndarray, np.ndarray]],
                    node_states: List[ThermalNode], base_epochs=2, batch_ops=1e-3, thermal_margin=5.0):
    """
    One FL round with semi-clairvoyant thermal throttling:
    - Predict next temperature; if near threshold, reduce local epochs by 1 (min 1).
    - Train locally; update thermal state; return averaged parameters and stats.
    """
    client_params, chosen_epochs = [], []
    thermal_viol = 0
    for (model, train_fn, (Xc, yc), node) in zip(models, train_funcs, data, node_states):
        predicted_T = node.T_amb + (node.T - node.T_amb)*np.exp(-1.0/node.tau) + node.k*(base_epochs * batch_ops)
        epochs = base_epochs if predicted_T <= (node.T_max - thermal_margin) else max(1, base_epochs - 1)
        train_fn(model, Xc, yc, epochs=epochs, lr=0.05, batch_size=64)
        T_after = node.step(epochs, batch_ops)
        if T_after > node.T_max:
            thermal_viol += 1
        client_params.append(model.params())
        chosen_epochs.append(epochs)
    # FedAvg aggregation
    avg_params = []
    for p_idx in range(len(client_params[0])):
        stacked = np.stack([cp[p_idx] for cp in client_params], axis=0)
        avg_params.append(stacked.mean(axis=0))
    stats = {"epochs_used": chosen_epochs,
             "thermal_violations": thermal_viol,
             "node_temps": [n.T for n in node_states],
             "node_energies": [n.energy for n in node_states]}
    return avg_params, stats

def evaluate_model(model, X, y):
    y_prob = model.forward(X)
    return accuracy(y, y_prob), cross_entropy(y, y_prob)

# ------------------------------
# Ledger overhead
# ------------------------------
def ledger_overhead(n_clients, commit_energy=0.01, commit_latency=0.05):
    """
    Lightweight ledger overhead per round:
      energy = n_clients * commit_energy
      latency = commit_latency
    """
    return n_clients*commit_energy, commit_latency

# ------------------------------
# XAI: Permutation Importance
# ------------------------------
def permutation_importance(model, X, y, n_repeats=5):
    """
    Global permutation importance: accuracy drop when shuffling each feature.
    Returns normalized importance and base accuracy.
    """
    base_acc, _ = evaluate_model(model, X, y)
    importances = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        drop = 0.0
        for _ in range(n_repeats):
            Xp = X.copy()
            rng.shuffle(Xp[:, j])
            acc_p, _ = evaluate_model(model, Xp, y)
            drop += (base_acc - acc_p)
        importances[j] = drop / n_repeats
    total = importances.sum()
    if total > 0:
        importances /= total
    return importances, base_acc

# ------------------------------
# Experiment Runner
# ------------------------------
def run_experiment(model_ctor, train_fn, label="REQNN-FL", n_rounds=6, base_epochs=2):
    """
    Federated experiment:
      - Sync global->local
      - Thermal-aware local training
      - Ledger overhead accounting
      - FedAvg aggregation
      - Track metrics per round
      - Final XAI importance
    """
    local_models = [model_ctor() for _ in clients]
    thermal_nodes = [ThermalNode() for _ in clients]
    global_model = model_ctor()
    history = {"round": [], "acc": [], "loss": [], "energy": [], "latency": [], "thermal_violations": []}
    total_energy, total_latency = 0.0, 0.0
    for r in range(1, n_rounds+1):
        for m in local_models:
            m.set_params(global_model.params())
        avg_params, stats = federated_round(local_models, [train_fn]*len(local_models), clients,
                                            thermal_nodes, base_epochs=base_epochs, batch_ops=1e-3)
        e_over, l_over = ledger_overhead(len(local_models))
        total_energy += sum(stats["node_energies"]) + e_over
        total_latency += l_over
        global_model.set_params(avg_params)
        acc, loss = evaluate_model(global_model, X_test, y_test)
        history["round"].append(r)
        history["acc"].append(acc)
        history["loss"].append(loss)
        history["energy"].append(total_energy)
        history["latency"].append(total_latency)
        history["thermal_violations"].append(stats["thermal_violations"])
    importances, base_acc = permutation_importance(global_model, X_test, y_test, n_repeats=5)
    return global_model, pd.DataFrame(history), importances

def make_reqnn(): return REQNNLite(n_features=10)
def make_lr():    return LRModel(n_features=10)

# ------------------------------
# Run: REQNN-FL vs LR-FL
# ------------------------------
if __name__ == "__main__":
    reqnn_model, reqnn_hist, reqnn_imp = run_experiment(make_reqnn, local_train, label="REQNN-FL", n_rounds=6, base_epochs=2)
    lr_model,    lr_hist,    lr_imp    = run_experiment(make_lr,    local_train_lr, label="LR-FL",    n_rounds=6, base_epochs=2)

    summary = pd.DataFrame({
        "Model": ["REQNN-FL", "LR-FL"],
        "Final Accuracy": [reqnn_hist["acc"].iloc[-1],   lr_hist["acc"].iloc[-1]],
        "Final Loss":     [reqnn_hist["loss"].iloc[-1],  lr_hist["loss"].iloc[-1]],
        "Total Energy (proxy)": [reqnn_hist["energy"].iloc[-1], lr_hist["energy"].iloc[-1]],
        "Total Ledger Latency": [reqnn_hist["latency"].iloc[-1], lr_hist["latency"].iloc[-1]],
        "Thermal Violations (sum)": [reqnn_hist["thermal_violations"].sum(), lr_hist["thermal_violations"].sum()],
    })

    print("\n=== Summary ===")
    print(summary.to_string(index=False))

    # ------------------------------
    # Plots + SAVE as PDF (publication-ready)
    # ------------------------------
    # Accuracy
    plt.figure(figsize=(6,4))
    plt.plot(reqnn_hist["round"], reqnn_hist["acc"], marker="o", label="REQNN-FL")
    plt.plot(lr_hist["round"],    lr_hist["acc"],    marker="s", label="LR-FL")
    plt.xlabel("Federated Round"); plt.ylabel("Global Test Accuracy")
    plt.title("Global Test Accuracy per Round")
    plt.grid(True, linestyle="--", alpha=0.5); plt.legend(); plt.tight_layout()
    plt.savefig("fig_accuracy.pdf", format="pdf", dpi=300)
    plt.show()

    # Loss
    plt.figure(figsize=(6,4))
    plt.plot(reqnn_hist["round"], reqnn_hist["loss"], marker="o", label="REQNN-FL")
    plt.plot(lr_hist["round"],    lr_hist["loss"],    marker="s", label="LR-FL")
    plt.xlabel("Federated Round"); plt.ylabel("Global Test Loss")
    plt.title("Global Test Loss per Round")
    plt.grid(True, linestyle="--", alpha=0.5); plt.legend(); plt.tight_layout()
    plt.savefig("fig_loss.pdf", format="pdf", dpi=300)
    plt.show()

    # Permutation Feature Importance
    plt.figure(figsize=(6,4))
    plt.bar(np.arange(10), reqnn_imp)
    plt.xlabel("Feature Index"); plt.ylabel("Importance")
    plt.title("Permutation Feature Importance (REQNN-FL)")
    plt.tight_layout()
    plt.savefig("fig_importance.pdf", format="pdf", dpi=300)
    plt.show()

    # ------------------------------
    # Save CSV artifacts (local)
    # ------------------------------
    summary_path    = "summary.csv"
    reqnn_hist_path = "reqnn_history.csv"
    lr_hist_path    = "lr_history.csv"

    summary.to_csv(summary_path, index=False)
    reqnn_hist.to_csv(reqnn_hist_path, index=False)
    lr_hist.to_csv(lr_hist_path, index=False)

    print("\nArtifacts saved locally:")
    print(" -", summary_path)
    print(" -", reqnn_hist_path)
    print(" -", lr_hist_path)
    print(" - fig_accuracy.pdf")
    print(" - fig_loss.pdf")
    print(" - fig_importance.pdf")

    # ============================================================
    # Save CSVs and Figures to Google Drive (Colab Environment)
    # ============================================================
    # If running in Google Colab, the following will copy outputs to your Drive:
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        import shutil
        # CSVs
        shutil.copy("summary.csv",         "/content/drive/MyDrive/summary.csv")
        shutil.copy("reqnn_history.csv",   "/content/drive/MyDrive/reqnn_history.csv")
        shutil.copy("lr_history.csv",      "/content/drive/MyDrive/lr_history.csv")
        # PDFs
        for fname in ["fig_accuracy.pdf", "fig_loss.pdf", "fig_importance.pdf"]:
            try:
                shutil.copy(fname, f"/content/drive/MyDrive/{fname}")
                print(f"Copied {fname} to Google Drive (MyDrive).")
            except FileNotFoundError:
                print(f"Warning: {fname} not found — please generate it before copying.")
        print("✅ All available artifacts copied to your Google Drive (MyDrive).")
    except Exception as e:
        print("Note: Google Colab Drive copy skipped (module not available).")
        print("You can manually upload files or adjust the destination paths if needed.")
