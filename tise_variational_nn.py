"""
Variational neural-network solver for the 1D time-independent Schrodinger equation.

Method overview
---------------
1. Dimensionless units: x is measured in units of x0 = sqrt(hbar / (m * omega)) and
   energies in units of hbar*omega, so H = -1/2 d^2/dx^2 + V(x). This keeps all terms
   of order one for single-precision training. SI values are recovered at the end
   with E_SI = E * hbar * omega and x_SI = x * x0 (computed in float64).
2. Ansatz: psi(x) = exp(-alpha x^2) f_theta(x), with the envelope width alpha > 0
   trained together with the network.
3. Loss: Rayleigh quotient <psi|H|psi>/<psi|psi> plus a normalisation penalty on
   integral |psi|^2 dx = L * mean(psi^2) (uniform sampling on [-L/2, L/2]).
4. Monte Carlo integration: points are drawn uniformly every epoch. This is Monte
   Carlo integration of the Rayleigh quotient, not importance-sampled (Metropolis)
   variational Monte Carlo.
5. Independent benchmarks: every run is compared with a finite-difference
   diagonalisation of the same Hamiltonian, and the harmonic oscillator also with
   its analytical ground state (E0 = 1/2, overlap).

Usage
-----
Interactive:                 python tise_variational_nn.py
Jupyter notebook:            run the file in a cell (it prompts for inputs), or
                             %run tise_variational_nn.py --potential harmonic
Non-interactive examples:
    python tise_variational_nn.py --potential harmonic
    python tise_variational_nn.py --potential double_well --a 0.5 --b 2.25
    python tise_variational_nn.py --potential asymmetric_double_well --a 0.5 --b 1.5 --c 0.05 --d 0
"""

import argparse
import atexit
import datetime
import os
import platform
import sys
import time

import numpy as np
import tensorflow as tf
import matplotlib


def _in_notebook():
    """True when running inside Jupyter / an IPython kernel."""
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and "IPKernelApp" in ip.config
    except Exception:
        return False


IN_NOTEBOOK = _in_notebook()
if not IN_NOTEBOOK:
    matplotlib.use("Agg")   # scripts/clusters: save figures without a display
import matplotlib.pyplot as plt


##########################################################################
# Command-line / interactive input
##########################################################################

parser = argparse.ArgumentParser(description="Variational NN solver for the 1D TISE")
parser.add_argument("--potential", choices=["harmonic", "double_well", "asymmetric_double_well"])
parser.add_argument("--a", type=float, default=None)
parser.add_argument("--b", type=float, default=None)
parser.add_argument("--c", type=float, default=None)
parser.add_argument("--d", type=float, default=None)
parser.add_argument("--L", type=float, default=12.0, help="domain length, x in [-L/2, L/2] (units of x0)")
parser.add_argument("--epochs", type=int, default=3000)
parser.add_argument("--samples", type=int, default=4096, help="Monte Carlo points per epoch")
parser.add_argument("--outdir", type=str, default=None, help="folder for results (default ./PINN_ASDD)")
parser.add_argument("--savename", type=str, default=None)
parser.add_argument("--seed", type=int, default=0)
# parse_known_args ignores the "-f kernel.json" argument that Jupyter passes to every kernel
args, _unknown = parser.parse_known_args()

potential_type = args.potential
a, b, c, d = args.a, args.b, args.c, args.d

if potential_type is None:   # interactive mode
    while True:
        potential_type = input("Enter potential type (harmonic, double_well, asymmetric_double_well): ").strip()
        if potential_type in ("harmonic", "double_well", "asymmetric_double_well"):
            break
        print("Unsupported potential type. Try again.")
    if potential_type == "double_well":
        a = float(input("Enter value for a (e.g., 0.5): "))
        b = float(input("Enter value for b (e.g., 2.25): "))
    elif potential_type == "asymmetric_double_well":
        a = float(input("Enter value for a (e.g., 0.5): "))
        b = float(input("Enter value for b (e.g., 1.5): "))
        c = float(input("Enter value for c (e.g., 0.05): "))
        d = float(input("Enter value for d (e.g., 0): "))

# Defaults for non-interactive runs (chosen so the double wells show tunnelling)
if potential_type == "double_well":
    a = 0.5 if a is None else a
    b = 2.25 if b is None else b
elif potential_type == "asymmetric_double_well":
    a = 0.5 if a is None else a
    b = 1.5 if b is None else b
    c = 0.05 if c is None else c
    d = 0.0 if d is None else d

default_dir = os.path.join(os.getcwd(), "PINN_ASDD")
if args.outdir is not None:
    save_dir = args.outdir
elif args.potential is None:   # interactive mode: ask for the folder first, then the file name
    entered = input(f"Enter the folder path to save the results (press Enter for {default_dir}): ").strip()
    save_dir = entered.strip('"').strip("'") if entered else default_dir
else:
    save_dir = default_dir
save_dir = os.path.abspath(os.path.expanduser(save_dir))
os.makedirs(save_dir, exist_ok=True)

savename = args.savename or (input("Enter the name to save the graphs (no extension): ").strip()
                             if args.potential is None else potential_type)
savename = savename or potential_type

# Reproducibility: set_random_seed seeds Python, NumPy, TensorFlow and the Keras weight
# initialisers (tf.random.set_seed alone does not reach Keras 3 initialisers), and op
# determinism makes TensorFlow kernels give bit-identical results on rerun.
tf.keras.utils.set_random_seed(args.seed)
tf.config.experimental.enable_op_determinism()


##########################################################################
# Log file: everything printed from here on is also written to <savename>_log.txt
##########################################################################

class _Tee:
    """Write to the console and the log file at the same time."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for st in self.streams:
            st.write(text)
        return len(text)

    def flush(self):
        for st in self.streams:
            st.flush()


log_path = os.path.join(save_dir, savename + "_log.txt")
_log_file = open(log_path, "w", encoding="utf-8")
_console = sys.stdout
sys.stdout = _Tee(_console, _log_file)


def _close_log():
    if sys.stdout is not _console:
        sys.stdout = _console
    if not _log_file.closed:
        _log_file.close()


atexit.register(_close_log)   # also restores the console if the run stops early

params = {"a": a, "b": b, "c": c, "d": d}
print("=" * 74)
print("Variational neural-network solver for the 1D TISE: run log")
print("=" * 74)
print(f"Date and time       : {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
print(f"Python / TensorFlow : {platform.python_version()} / {tf.__version__}  ({platform.system()})")
print(f"Potential           : {potential_type}")
print("Parameters          : " + (", ".join(f"{k} = {v}" for k, v in params.items() if v is not None)
                                  if potential_type != "harmonic" else "V(x) = x^2 / 2"))
print(f"Domain              : x in [{-args.L / 2:g}, {args.L / 2:g}] (units of x0)")
print(f"Training            : max {args.epochs} epochs, {args.samples} Monte Carlo points per epoch, seed {args.seed}")
print(f"Results folder      : {save_dir}")
print(f"File prefix         : {savename}")
print("=" * 74 + "\n")


##########################################################################
# Physical constants (float64, only used to convert results back to SI)
##########################################################################

hbar = 6.62607015e-34 / (2.0 * np.pi)   # J s
m_e = 9.10938356e-31                     # kg
omega = 1.0e15                           # rad/s
x0_SI = np.sqrt(hbar / (m_e * omega))    # length unit, m
E_unit_SI = hbar * omega                 # energy unit, J


##########################################################################
# Potential energy (dimensionless: x in units of x0, V in units of hbar*omega)
##########################################################################

def V(x):
    if potential_type == "harmonic":
        return 0.5 * x ** 2
    if potential_type == "double_well":
        return a * x ** 4 - b * x ** 2
    if potential_type == "asymmetric_double_well":
        return a * (x ** 2 - b ** 2) ** 2 + c * (x - d)
    raise ValueError("Unsupported potential type")


##########################################################################
# Wavefunction: psi(x) = exp(-alpha x^2) * f_theta(x), alpha > 0 learnable
##########################################################################

class Wavefunction(tf.keras.Model):
    def __init__(self, num_hidden=128, alpha0=0.25):
        super().__init__()
        self.layer1 = tf.keras.layers.Dense(num_hidden, activation="tanh")
        self.layer2 = tf.keras.layers.Dense(num_hidden // 2, activation="tanh")
        self.layer3 = tf.keras.layers.Dense(num_hidden // 4, activation="tanh")
        self.layer4 = tf.keras.layers.Dense(1, activation=None)
        # alpha = softplus(raw), initialised so that alpha = alpha0
        raw0 = float(np.log(np.expm1(alpha0)))
        self.raw_alpha = self.add_weight(name="raw_alpha", shape=(), trainable=True,
                                         initializer=tf.keras.initializers.Constant(raw0))

    @property
    def alpha(self):
        return tf.nn.softplus(self.raw_alpha)

    def call(self, x):
        f = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return tf.exp(-self.alpha * tf.square(x)) * f


wavefunction = Wavefunction(num_hidden=128)
wavefunction(tf.zeros((1, 1)))   # build the weights


##########################################################################
# Derivatives by automatic differentiation and the local Hamiltonian
##########################################################################

def psi_and_d2psi(x):
    with tf.GradientTape() as t2:
        t2.watch(x)
        with tf.GradientTape() as t1:
            t1.watch(x)
            psi = wavefunction(x)
        dpsi = t1.gradient(psi, x)
    d2psi = t2.gradient(dpsi, x)
    return psi, d2psi


def rayleigh_quotient(x):
    """Monte Carlo estimate of <psi|H|psi>/<psi|psi> on uniform samples x."""
    psi, d2psi = psi_and_d2psi(x)
    H_psi = -0.5 * d2psi + V(x) * psi
    num = tf.reduce_mean(psi * H_psi)
    den = tf.reduce_mean(tf.square(psi))
    return num / (den + 1e-12), den


##########################################################################
# Training: energy minimisation with a normalisation penalty
##########################################################################

L = args.L
lam_norm = 0.1
lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=2e-3, decay_steps=500, decay_rate=0.8)
optimizer = tf.keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=1e-5)


@tf.function
def train_step(x):
    with tf.GradientTape() as tape:
        energy, den = rayleigh_quotient(x)
        norm = L * den                         # Monte Carlo estimate of integral |psi|^2 dx
        loss = energy + lam_norm * tf.square(norm - 1.0)
    grads = tape.gradient(loss, wavefunction.trainable_variables)
    optimizer.apply_gradients(zip(grads, wavefunction.trainable_variables))
    return energy


# Fixed dense grid for a low-noise energy estimate used for monitoring / early stopping
x_eval = tf.constant(np.linspace(-L / 2, L / 2, 4001).reshape(-1, 1), dtype=tf.float32)

energy_history, eval_history = [], []
t_start = time.time()
best_eval, patience, wait = np.inf, 400, 0
for epoch in range(args.epochs):
    x_batch = tf.random.uniform((args.samples, 1), -L / 2, L / 2)   # fresh Monte Carlo points
    energy_history.append(float(train_step(x_batch)))
    if epoch % 25 == 0 or epoch == args.epochs - 1:
        e_eval = float(rayleigh_quotient(x_eval)[0])
        eval_history.append((epoch + 1, e_eval))
        print(f"Epoch {epoch + 1:5d}/{args.epochs}  E_MC = {energy_history[-1]:.6f}  "
              f"E_grid = {e_eval:.6f}  alpha = {float(wavefunction.alpha):.4f}  [hbar*omega]")
        if e_eval < best_eval - 1e-5:
            best_eval, wait = e_eval, 0
        else:
            wait += 25
            if wait >= patience:
                print(f"Stopping at epoch {epoch + 1}: grid energy has not improved for {patience} epochs.")
                break


##########################################################################
# Independent benchmark 1: finite-difference diagonalisation (float64)
##########################################################################

def finite_difference_ground_state(V_np, L_fd=14.0, n=2801):
    x = np.linspace(-L_fd / 2, L_fd / 2, n)
    h = x[1] - x[0]
    main = 1.0 / h ** 2 + V_np(x)
    off = -0.5 / h ** 2 * np.ones(n - 1)
    H = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    w, v = np.linalg.eigh(H)
    psi0 = v[:, 0] / np.sqrt(h)                  # normalised on the grid
    return x, w[0], w[1], psi0


x_fd, E0_fd, E1_fd, psi_fd = finite_difference_ground_state(lambda x: V(x))

# Learned wavefunction on the same grid, normalised, sign aligned
psi_nn = wavefunction(tf.constant(x_fd.reshape(-1, 1), dtype=tf.float32)).numpy().ravel().astype(np.float64)
psi_nn /= np.sqrt(np.trapezoid(psi_nn ** 2, x_fd))
if np.trapezoid(psi_nn * psi_fd, x_fd) < 0:
    psi_nn = -psi_nn
overlap_fd = abs(np.trapezoid(psi_nn * psi_fd, x_fd))
E_nn = float(rayleigh_quotient(x_eval)[0])

print(f"\nTraining time: {time.time() - t_start:.1f} s over {len(energy_history)} epochs")
print("\n================ Results (dimensionless, hbar*omega units) ================")
print(f"Network energy            E_NN  = {E_nn:.6f}")
print(f"Finite-difference energy  E0_FD = {E0_fd:.6f}   (first excited E1_FD = {E1_fd:.6f})")
print(f"Relative energy error           = {abs(E_nn - E0_fd) / max(abs(E0_fd), 1e-12) * 100:.3f} %")
print(f"Overlap |<psi_NN|psi_FD>|        = {overlap_fd:.5f}")
print(f"Learned envelope width alpha    = {float(wavefunction.alpha):.4f}")

if potential_type != "harmonic":
    p_nn = np.trapezoid((psi_nn ** 2)[x_fd < 0], x_fd[x_fd < 0])
    p_fd = np.trapezoid((psi_fd ** 2)[x_fd < 0], x_fd[x_fd < 0])
    print(f"Probability in left well x<0:  NN = {p_nn:.4f}   FD = {p_fd:.4f}")
    gap_label = "Tunnel splitting E1 - E0 (FD)" if potential_type == "double_well" else "Energy gap E1 - E0 (FD)     "
    print(f"{gap_label}   = {E1_fd - E0_fd:.6f}")


##########################################################################
# Independent benchmark 2: analytical harmonic oscillator
##########################################################################

if potential_type == "harmonic":
    psi_exact = np.pi ** -0.25 * np.exp(-x_fd ** 2 / 2.0)     # dimensionless ground state
    overlap_exact = abs(np.trapezoid(psi_nn * psi_exact, x_fd))
    print(f"Analytical E0 = 0.5;  relative error = {abs(E_nn - 0.5) / 0.5 * 100:.3f} %")
    print(f"Overlap with analytical ground state = {overlap_exact:.5f}")

print("\n---------------- Same results in SI units ----------------")
print(f"x0 = sqrt(hbar/(m omega)) = {x0_SI:.4e} m,  hbar*omega = {E_unit_SI:.4e} J")
print(f"E_NN  = {E_nn * E_unit_SI:.4e} J,  E0_FD = {E0_fd * E_unit_SI:.4e} J")
if potential_type == "harmonic":
    print(f"Analytical hbar*omega/2 = {0.5 * E_unit_SI:.4e} J")


##########################################################################
# Plots
##########################################################################

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 13, "axes.labelsize": 15, "axes.titlesize": 14,
    "axes.linewidth": 1.1, "legend.fontsize": 11.5, "legend.frameon": True,
    "legend.framealpha": 0.92, "legend.edgecolor": "0.75", "savefig.bbox": "tight",
})

C_NN, C_REF, C_EXACT, C_V, C_E = "#1f5fbf", "black", "#d62728", "#c0392b", "0.45"


def style(ax, right=True):
    ax.minorticks_on()
    ax.tick_params(which="major", direction="in", length=6, width=1.1, top=True, right=right)
    ax.tick_params(which="minor", direction="in", length=3, width=0.8, top=True, right=right)


def panel_label(ax, letter, heading):
    """Panel label on the left-hand side with a small heading, e.g. '(a) Energy'."""
    ax.text(0.0, 1.02, rf"$\bf{{({letter})}}$  {heading}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=13)


def save(fig, name):
    base = os.path.join(save_dir, savename + name)
    fig.savefig(base + ".jpg", dpi=400)
    fig.savefig(base + ".pdf")


mask = np.abs(x_fd) <= min(L / 2, 4.5)   # plotting window where psi is non-negligible
xm = x_fd[mask]

# ---------------------------------------------------------------- Figure 1: energy convergence
fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True,
                                 gridspec_kw={"height_ratios": [1.4, 1], "hspace": 0.18})
epochs_mc = np.arange(1, len(energy_history) + 1)
ep, ev = map(np.array, zip(*eval_history))
ax_a.plot(epochs_mc, energy_history, color="#9db8e0", lw=0.7, label="Monte Carlo estimate")
ax_a.plot(ep, ev, color=C_NN, lw=1.8, label="Grid estimate")
ax_a.axhline(E0_fd, color=C_EXACT, ls="--", lw=1.3, label=rf"Finite difference $E_0={E0_fd:.4f}$")
ax_a.set_ylabel(r"Energy ($\hbar\omega$)")
span = max(np.max(ev) - E0_fd, 1e-3)
ax_a.set_ylim(E0_fd - 0.08 * span, E0_fd + 1.1 * span)
ax_a.legend(loc="upper right")
style(ax_a)
panel_label(ax_a, "a", "Variational energy during training")

rel_err = np.abs(ev - E0_fd) / max(abs(E0_fd), 1e-12)
ax_b.semilogy(ep, rel_err, color=C_NN, lw=1.6, marker="o", ms=2.5)
ax_b.set_xlabel("Epoch")
ax_b.set_ylabel(r"$|E_{\rm NN}-E_0|/|E_0|$")
ax_b.grid(True, which="major", axis="y", ls=":", lw=0.7, color="0.7")
style(ax_b)
panel_label(ax_b, "b", "Relative energy error (grid estimate)")
save(fig, "_energy_convergence")

# ---------------------------------------------------------------- Figure 2: wavefunction and residual
fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True,
                                 gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.18})
ax_a.plot(xm, psi_nn[mask], color=C_NN, lw=2.4, label=r"Network $\psi_{\rm NN}(x)$")
ax_a.plot(xm, psi_fd[mask], color=C_REF, ls="--", lw=1.4, label=r"Finite difference $\psi_0(x)$")
res_fd = psi_nn[mask] - psi_fd[mask]
res_list = [res_fd]
if potential_type == "harmonic":
    psi_an = np.pi ** -0.25 * np.exp(-xm ** 2 / 2)
    res_list.append(psi_nn[mask] - psi_an)
res_max = max(np.max(np.abs(r)) for r in res_list)
k = int(np.floor(np.log10(res_max))) if res_max > 0 else 0   # residual shown in units of 10^k
ax_b.plot(xm, res_fd / 10.0 ** k, color=C_NN, lw=1.6, label="NN $-$ FD")
if potential_type == "harmonic":
    ax_a.plot(xm, psi_an, color=C_EXACT, ls=":", lw=2.0, label=r"Analytical $\pi^{-1/4}e^{-x^2/2}$")
    ax_b.plot(xm, res_list[1] / 10.0 ** k, color=C_EXACT, ls=":", lw=1.6, label="NN $-$ analytical")
ax_a.set_ylabel(r"$\psi(x)$")
ax_a.set_ylim(top=1.3 * np.max(np.abs(psi_fd[mask])))
ax_a.legend(loc="upper right", title=rf"overlap $=\,{overlap_fd:.5f}$", title_fontsize=11.5)
style(ax_a)
panel_label(ax_a, "a", "Ground-state wavefunction")

ax_b.axhline(0.0, color="0.6", lw=0.8)
ax_b.set_xlabel(r"$x\ (x_0)$")
ax_b.set_ylabel(rf"$\Delta\psi(x)\ (\times 10^{{{k}}})$")
ax_b.set_ylim(-1.7 * res_max / 10.0 ** k, 1.7 * res_max / 10.0 ** k)
ax_b.legend(loc="upper right", ncol=2, fontsize=10.5)
style(ax_b)
panel_label(ax_b, "b", "Residual with respect to the reference")
save(fig, "_wavefunction")

# ---------------------------------------------------------------- Figure 3: potential and density
fig, ax1 = plt.subplots(figsize=(8, 5))
V_m = V(xm)
V_min = float(np.min(V_m))
v_top = V_min + 4.0 * (E_nn - V_min) + 1.0           # zoom on the wells, not the walls
l1, = ax1.plot(xm, V_m, color=C_V, lw=2.0, label=r"$V(x)$")
l4 = ax1.axhline(E_nn, color=C_E, ls=":", lw=1.4, label=rf"$E_{{\rm NN}}={E_nn:.4f}\,\hbar\omega$")
ax1.set_ylim(V_min - 0.06 * (v_top - V_min), v_top)
ax1.set_xlabel(r"$x\ (x_0)$")
ax1.set_ylabel(r"$V(x)\ (\hbar\omega)$", color=C_V)
ax1.tick_params(axis="y", colors=C_V)
ax1.spines["left"].set_color(C_V)

ax2 = ax1.twinx()
dens_nn, dens_fd = psi_nn[mask] ** 2, psi_fd[mask] ** 2
ax2.fill_between(xm, 0, dens_nn, color=C_NN, alpha=0.15, lw=0)
l2, = ax2.plot(xm, dens_nn, color=C_NN, lw=2.2, label=r"$|\psi_{\rm NN}(x)|^2$")
l3, = ax2.plot(xm, dens_fd, color=C_REF, ls="--", lw=1.3, label=r"$|\psi_0(x)|^2$ (FD)")
d_max = max(dens_nn.max(), dens_fd.max())
ax2.set_ylim(-0.06 * 1.45 * d_max, 1.45 * d_max)     # same relative baseline as V axis, room for legend
ax2.set_ylabel(r"$|\psi(x)|^2$", color=C_NN)
ax2.tick_params(axis="y", colors=C_NN)
ax2.spines["right"].set_color(C_NN)
ax2.spines["left"].set_color(C_V)

style(ax1, right=False)
ax2.minorticks_on()
ax2.tick_params(which="major", direction="in", length=6, width=1.1)
ax2.tick_params(which="minor", direction="in", length=3, width=0.8)
handles = [l1, l4, l2, l3]
ax2.legend(handles, [h.get_label() for h in handles], loc="upper right")
names = {"harmonic": "Harmonic oscillator", "double_well": "Symmetric double well",
         "asymmetric_double_well": "Asymmetric double well"}
ax1.set_title(f"{names[potential_type]}: potential and ground-state density", pad=10)
save(fig, "_potential_vs_PDF")

print(f"\nFigures saved in {save_dir}")
print(f"Log saved in {log_path}")
_close_log()
if IN_NOTEBOOK:
    plt.show()
