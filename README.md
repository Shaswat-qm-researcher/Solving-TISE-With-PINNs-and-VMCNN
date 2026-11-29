# Variational Neural-Network Solver for the 1D Schrödinger Equation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![TensorFlow 2.21](https://img.shields.io/badge/TensorFlow-2.21-orange.svg)](https://www.tensorflow.org/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24660696.svg)](https://doi.org/10.5281/zenodo.24660696)

![Schematic of the PINN / VMCNN framework](figures/VMCNN_framework.jpg)

This repository implements a physics-informed variational neural network (PINN, also called a variational Monte Carlo neural network, VMCNN) in TensorFlow that finds the **ground-state wavefunction and energy** of the one-dimensional time-independent Schrödinger equation. The network represents the wavefunction, and training minimises the energy expectation value (the Rayleigh quotient), estimated by Monte Carlo integration. By the variational principle, the minimum is the ground state.

Every run is checked against two independent references: a **finite-difference diagonalisation** of the same Hamiltonian, and, for the harmonic oscillator, the **analytical solution**. The code reports the energy error, the wavefunction overlap and, for double wells, the probability in each well, so the accuracy of each result is measured rather than assumed.

Supported potentials: harmonic oscillator, symmetric double well and asymmetric double well (tunnelling).

## Contents

- [Verified results](#verified-results)
- [Repository structure](#repository-structure)
- [Method](#method)
- [Usage](#usage)
- [Customisation](#customisation)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Possible extensions](#possible-extensions)
- [Citation](#citation)
- [References](#references)
- [License and contact](#license-and-contact)

---

## Verified results

The results below are from `tise_variational_nn.py` with default settings (seed 0, CPU, Python 3.12.12, TensorFlow 2.21.0, Windows). Energies are in units of $\hbar\omega$. Every number in the table is copied from the run log in [`results/`](results/).

| Potential | Parameters | $E_{\rm NN}$ | Reference $E_0$ | Rel. error | Overlap | $P(x<0)$ NN / reference | Epochs |
|---|---|---|---|---|---|---|---|
| Harmonic oscillator | n/a | 0.500143 | 0.5 (analytical) | 0.029 % | 0.99995 | n/a | 1076 |
| Symmetric double well | $a=0.5,\ b=2.25$ | −1.238239 | −1.239742 (FD) | 0.121 % | 0.99981 | 0.507 / 0.500 | 2201 |
| Asymmetric double well | $a=0.5,\ b=1.5,\ c=0.05,\ d=0$ | 1.268463 | 1.267077 (FD) | 0.109 % | 0.99988 | 0.821 / 0.826 | 1701 |

In SI units, the harmonic-oscillator energy is $E_{\rm NN} = 5.2744\times10^{-20}$ J, against the exact $\hbar\omega/2 = 5.2729\times10^{-20}$ J for an electron with $\omega = 10^{15}$ rad/s.

The finite-difference reference also gives the gap to the first excited state: the tunnel splitting $E_1-E_0 = 0.141316\,\hbar\omega$ for the symmetric double well and $E_1-E_0 = 0.189563\,\hbar\omega$ for the asymmetric double well.

The asymmetric double well shows tunnelling: in the reference ground state about 17 % of the probability sits in the shallower right-hand well (18 % in the network solution), a quantum effect that a classical particle at the potential minimum would not show.

**Reproducibility.** The script seeds Python, NumPy, TensorFlow and the Keras weight initialisers (`tf.keras.utils.set_random_seed`) and enables TensorFlow op determinism, so rerunning a command with the same software gives bit-identical results. Rerunning the three commands in [Usage](#usage) with Python 3.12.12 and TensorFlow 2.21.0 reproduces the logs in `results/` exactly, apart from the date, folder and training time. Other TensorFlow versions or CPUs can give slightly different digits at the same accuracy.

### Figures

Potential and ground-state probability density (network and finite-difference reference):

| Harmonic oscillator | Symmetric double well | Asymmetric double well |
|---|---|---|
| ![](results/harmonic_potential/harmonic_potential_vs_PDF.jpg) | ![](results/double_well_potential/double_well_potential_vs_PDF.jpg) | ![](results/asymmetric_double_well_potential/asymmetric_double_well_potential_vs_PDF.jpg) |

<details>
<summary><b>Wavefunctions and residuals</b></summary>

| Harmonic oscillator | Symmetric double well | Asymmetric double well |
|---|---|---|
| ![](results/harmonic_potential/harmonic_wavefunction.jpg) | ![](results/double_well_potential/double_well_wavefunction.jpg) | ![](results/asymmetric_double_well_potential/asymmetric_double_well_wavefunction.jpg) |

</details>

<details>
<summary><b>Energy convergence during training</b></summary>

| Harmonic oscillator | Symmetric double well | Asymmetric double well |
|---|---|---|
| ![](results/harmonic_potential/harmonic_energy_convergence.jpg) | ![](results/double_well_potential/double_well_energy_convergence.jpg) | ![](results/asymmetric_double_well_potential/asymmetric_double_well_energy_convergence.jpg) |

</details>

Each figure is provided as vector PDF (for papers and slides) and JPG (for viewing).

---

## Repository structure

```
Solving-TISE-With-PINNs-and-VMCNN/
├── tise_variational_nn.py              # solver: training, benchmarks, figures and log
├── requirements.txt                    # Python dependencies
├── figures/
│   └── VMCNN_framework.jpg             # schematic of the method
├── results/                            # reference runs (default settings, seed 0)
│   ├── harmonic_potential/
│   │   ├── harmonic_log.txt                         # run settings, training progress, results
│   │   ├── harmonic_energy_convergence.pdf / .jpg
│   │   ├── harmonic_wavefunction.pdf / .jpg
│   │   └── harmonic_potential_vs_PDF.pdf / .jpg
│   ├── double_well_potential/
│   │   ├── double_well_log.txt
│   │   ├── double_well_energy_convergence.pdf / .jpg
│   │   ├── double_well_wavefunction.pdf / .jpg
│   │   └── double_well_potential_vs_PDF.pdf / .jpg
│   └── asymmetric_double_well_potential/
│       ├── asymmetric_double_well_log.txt
│       ├── asymmetric_double_well_energy_convergence.pdf / .jpg
│       ├── asymmetric_double_well_wavefunction.pdf / .jpg
│       └── asymmetric_double_well_potential_vs_PDF.pdf / .jpg
├── CITATION.cff                        # citation metadata ("Cite this repository" on GitHub)
├── .zenodo.json                        # metadata for the Zenodo archive and DOI
├── LICENSE                             # MIT licence
└── README.md
```

### Structure of `tise_variational_nn.py`

```
├── Command-line / interactive input      (potential, parameters, output folder, file prefix)
├── Log file                              (everything printed is also written to <savename>_log.txt)
├── Physical constants                    (ħ, mₑ, ω; only used to convert results to SI)
├── Potential energy V(x)                 (dimensionless)
├── Wavefunction model                    (ψ = exp(−αx²) · f_θ(x), α learnable)
├── Derivatives and Hamiltonian           (nested tf.GradientTape for d²ψ/dx²)
├── Training loop                         (Rayleigh quotient + normalisation penalty, early stopping)
├── Benchmark 1: finite differences       (float64 diagonalisation, E₀, E₁, ψ₀)
├── Benchmark 2: analytical oscillator    (E₀ = 1/2, overlap)
└── Plots                                 (energy convergence, wavefunction + residual, V(x) vs |ψ|²)
```

---

## Method

### Time-independent Schrödinger equation

In one dimension,

$$
\hat H\psi(x) = \left[-\frac{\hbar^2}{2m}\frac{d^2}{dx^2} + V(x)\right]\psi(x) = E\,\psi(x),
$$

and a physical (bound-state) wavefunction must be square-integrable and normalised,

$$
\int_{-\infty}^{\infty} |\psi(x)|^2\,dx = 1, \qquad \lim_{x\to\pm\infty}\psi(x) = 0 .
$$

### Dimensionless Hamiltonian

Lengths are measured in units of the oscillator length $x_0=\sqrt{\hbar/m\omega}$ and energies in units of $\hbar\omega$. The Schrödinger equation then becomes

$$
\hat H\psi = \left[-\frac{1}{2}\frac{d^2}{dx^2} + V(x)\right]\psi = E\psi .
$$

Working in natural units keeps every term of order one, which is important for stable single-precision training (in SI units, $\hbar^2 \approx 1.1\times10^{-68}$ lies outside the float32 range). Results are converted back to SI at the end in double precision, with $E_{\rm SI}=E\,\hbar\omega$ and $x_{\rm SI}=x\,x_0$.

### Physical constants (used only for the SI conversion)

| Quantity | Value |
|---|---|
| Reduced Planck constant $\hbar = h/2\pi$ | $1.054572\times10^{-34}$ J s |
| Electron mass $m_e$ | $9.109384\times10^{-31}$ kg |
| Angular frequency $\omega$ | $1.0\times10^{15}$ rad/s |
| Length unit $x_0=\sqrt{\hbar/m_e\omega}$ | $3.4025\times10^{-10}$ m |
| Energy unit $\hbar\omega$ | $1.0546\times10^{-19}$ J |

### Potentials (dimensionless)

| Name | $V(x)$ | Default parameters | Physical picture |
|---|---|---|---|
| `harmonic` | $\tfrac12 x^2$ | n/a | single well; exact solution known |
| `double_well` | $a x^4 - b x^2$ | $a=0.5,\ b=2.25$ | two symmetric minima at $x=\pm\sqrt{b/2a}$; ground state symmetric, split from the first excited state by tunnelling |
| `asymmetric_double_well` | $a(x^2-b^2)^2 + c(x-d)$ | $a=0.5,\ b=1.5,\ c=0.05,\ d=0$ | wells near $x=\pm b$; the tilt $c$ makes the left well deeper, so the ground state is mostly localised there |

Here $a$ sets the curvature of the walls, $b$ the separation (and, for the symmetric well, the depth) of the wells, $c$ the asymmetry and $d$ the offset of the tilt. The default double-well parameters put the barrier above the zero-point energy, so the ground state spreads over both wells by tunnelling.

### Wavefunction ansatz and network

$$
\psi_\theta(x) = e^{-\alpha x^2}\, f_\theta(x), \qquad \alpha = \mathrm{softplus}(\tilde\alpha) > 0 ,
$$

where $f_\theta$ is a fully connected network (1 → 128 → 64 → 32 → 1, tanh activations). The Gaussian envelope enforces $\psi\to0$ as $|x|\to\infty$. Its width $\alpha$ is trained together with the network, so that the envelope does not suppress the wavefunction inside the wells of a double-well potential.

```python
class Wavefunction(tf.keras.Model):
    def __init__(self, num_hidden=128, alpha0=0.25):
        super().__init__()
        self.layer1 = tf.keras.layers.Dense(num_hidden, activation="tanh")        # 128
        self.layer2 = tf.keras.layers.Dense(num_hidden // 2, activation="tanh")   # 64
        self.layer3 = tf.keras.layers.Dense(num_hidden // 4, activation="tanh")   # 32
        self.layer4 = tf.keras.layers.Dense(1, activation=None)                   # 1
        self.raw_alpha = ...   # trainable; alpha = softplus(raw_alpha), initialised to alpha0

    def call(self, x):
        f = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return tf.exp(-self.alpha * tf.square(x)) * f
```

The network input is the position $x$ only; the potential enters through the Hamiltonian in the loss.

### Loss function

The energy is the Rayleigh quotient, estimated by Monte Carlo integration over $N$ points drawn uniformly from $[-L/2, L/2]$:

$$
E[\psi_\theta] = \frac{\langle\psi_\theta|\hat H|\psi_\theta\rangle}{\langle\psi_\theta|\psi_\theta\rangle}
\approx \frac{\sum_i \psi_\theta(x_i)\,\hat H\psi_\theta(x_i)}{\sum_i \psi_\theta(x_i)^2}.
$$

The kinetic term uses exact second derivatives from automatic differentiation (nested `tf.GradientTape`). Since the Rayleigh quotient does not depend on the overall scale of $\psi$, a small penalty fixes the normalisation:

$$
\mathcal L = E[\psi_\theta] + \lambda\left(L\,\overline{\psi_\theta^2} - 1\right)^2, \qquad \lambda = 0.1,
$$

where $L\,\overline{\psi^2}$ is the Monte Carlo estimate of $\int|\psi|^2dx$.

New Monte Carlo points are drawn every epoch. Note that the sampling is **uniform**. This is Monte Carlo integration of the Rayleigh quotient, not variational Monte Carlo in the strict sense, which samples from $|\psi|^2$ with the Metropolis algorithm.

### Variational principle

Let $\{\phi_n\}$ be the eigenstates of $\hat H$, with $\hat H\phi_n = E_n\phi_n$ and $E_0 < E_1 \le E_2 \le \dots$. Any normalised trial state can be expanded as $\psi = \sum_n c_n\phi_n$ with $\sum_n |c_n|^2 = 1$, so

$$
E[\psi] = \langle\psi|\hat H|\psi\rangle = \sum_n |c_n|^2 E_n \;\ge\; E_0 ,
$$

with equality only for the ground state $\psi=\phi_0$. Minimising $E[\psi_\theta]$ therefore drives the network towards the ground state, up to the expressiveness of the ansatz and the accuracy of the optimisation. This is why an independent reference is essential.

### Training and monitoring

- **Optimiser:** AdamW (weight decay $10^{-5}$), learning rate $2\times10^{-3}$ with exponential decay (factor 0.8 every 500 steps).
- **Sampling:** 4096 Monte Carlo points per step, $L = 12\,x_0$.
- **Monitoring:** every 25 epochs the energy is evaluated on a fixed dense grid (4001 points), which is less noisy than the Monte Carlo estimate.
- **Early stopping:** training stops when the grid energy has not improved by more than $10^{-5}$ for 400 epochs, or after 3000 epochs.

### Independent benchmarks

1. **Finite differences (all potentials):** the Hamiltonian is discretised on 2801 points over $[-7, 7]$ and diagonalised in double precision. This gives $E_0$, $E_1$ and $\psi_0$. For the symmetric double well, $E_1-E_0$ is the tunnel splitting.
2. **Analytical (harmonic oscillator):** $E_0 = 1/2$ and $\psi_0(x) = \pi^{-1/4}e^{-x^2/2}$. More generally, the oscillator eigenstates are $\psi_n(x) = (2^n n!\sqrt{\pi})^{-1/2} H_n(x)\, e^{-x^2/2}$ with $E_n = n + \tfrac12$, where $H_n$ are the Hermite polynomials.

The overlap $|\langle\psi_{\rm NN}|\psi_{\rm ref}\rangle| = \left|\int \psi_{\rm NN}(x)\,\psi_{\rm ref}(x)\,dx\right|$ is computed after normalising both functions on the same grid.

---

## Usage

### Requirements

Python ≥ 3.10 with

```bash
pip install -r requirements.txt
```

(`tensorflow>=2.18`, `numpy>=2.0`, `matplotlib>=3.7`). NumPy 2 is required because the script uses `numpy.trapezoid`. The reference runs used Python 3.12.12 and TensorFlow 2.21.0 on CPU; no GPU is needed.

### Running

Interactive mode prompts for the potential and its parameters, then the folder for the results (press Enter for `./PINN_ASDD`) and a name for the figure files:

```bash
python tise_variational_nn.py
```

1. **Choose the potential:** `harmonic`, `double_well` or `asymmetric_double_well`.
2. **Enter the parameters** $a, b$ (double well) or $a, b, c, d$ (asymmetric double well).
3. **Choose the output folder** and a **name** for the figure files.

Non-interactive examples:

```bash
python tise_variational_nn.py --potential harmonic
python tise_variational_nn.py --potential double_well --a 0.5 --b 2.25
python tise_variational_nn.py --potential asymmetric_double_well --a 0.5 --b 1.5 --c 0.05 --d 0
```

To reproduce the folders in `results/`:

```bash
python tise_variational_nn.py --potential harmonic --outdir results/harmonic_potential
python tise_variational_nn.py --potential double_well --outdir results/double_well_potential
python tise_variational_nn.py --potential asymmetric_double_well --outdir results/asymmetric_double_well_potential
```

In a Jupyter notebook, paste the script into a cell and run it (it prompts for the inputs and shows the figures inline), or run the file with arguments:

```python
%run tise_variational_nn.py --potential asymmetric_double_well --a 0.5 --b 1.5 --c 0.05 --d 0
```

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--potential` | interactive | `harmonic`, `double_well` or `asymmetric_double_well` |
| `--a --b --c --d` | see the potentials table | potential parameters (dimensionless) |
| `--L` | 12.0 | domain length in units of $x_0$ |
| `--epochs` | 3000 | maximum number of epochs |
| `--samples` | 4096 | Monte Carlo points per epoch |
| `--outdir` | `./PINN_ASDD` | folder for the results (created if needed) |
| `--savename` | potential name | prefix for figure files |
| `--seed` | 0 | random seed |

Each run takes about 30 to 60 seconds on a laptop CPU. With the same seed and software, a rerun gives bit-identical results.

### Output

The console shows the network energy, the finite-difference and (for the harmonic oscillator) analytical references, the relative error, the overlap, the learned envelope width, the probability in each well, and the energy in SI units.

A log file `<savename>_log.txt` in the same folder records the run settings (date, software versions, potential and parameters, domain, training settings), the training progress, the training time and all results.

Figures are saved in the chosen folder (default `./PINN_ASDD/`) as 400 dpi JPG and vector PDF:

| File | Content |
|---|---|
| `*_energy_convergence` | (a) Monte Carlo and grid energy during training with the finite-difference $E_0$; (b) relative energy error on a log scale |
| `*_wavefunction` | (a) learned $\psi(x)$ against the finite-difference (and analytical) ground state, with the overlap; (b) residual $\psi_{\rm NN}-\psi_{\rm ref}$ |
| `*_potential_vs_PDF` | $V(x)$, the energy level and the learned and reference $\lvert\psi\rvert^2$ on a second axis |

### What to check in a run

- **Energy:** the grid estimate should decrease and level off close to the finite-difference $E_0$ (it can never go below it, by the variational principle, up to discretisation error).
- **Wavefunction:** smooth, decaying to zero at the edges of the domain, with no node (a ground state has none), and with the symmetry of the potential where there is one.
- **Overlap and residual:** an overlap close to 1 and a small, structureless residual.

---

## Customisation

**Larger network**

```python
wavefunction = Wavefunction(num_hidden=256)   # 256 → 128 → 64 → 1
```

**New potential:** add a branch to `V(x)` (dimensionless units, written with operations that work on both TensorFlow tensors and NumPy arrays) and add its name to the `--potential` choices:

```python
def V(x):
    ...
    if potential_type == "my_potential":
        return 0.5 * x ** 2 + 0.1 * x ** 4
```

The finite-difference benchmark and all plots then work without further changes.

**Domain, training length and sampling:** use `--L`, `--epochs` and `--samples`. The learning-rate schedule and the normalisation weight are set in the training section (`ExponentialDecay(...)`, `lam_norm`).

---

## Troubleshooting

| Problem | What to try |
|---|---|
| `AttributeError: module 'numpy' has no attribute 'trapezoid'` | upgrade to NumPy ≥ 2.0 (and TensorFlow ≥ 2.18) |
| Energy still decreasing when training ends | increase `--epochs` |
| Energy noisy or unstable | increase `--samples`, or lower the initial learning rate |
| Wavefunction cut off at the edges | increase `--L` (the wavefunction must be negligible at $\pm L/2$) |
| Wrong state (wavefunction has a node) or poor overlap | try another `--seed`, a larger network or more epochs; compare with the finite-difference reference |
| Slow training | a GPU is used automatically if TensorFlow detects one; fewer `--samples` also speeds up each epoch |

---

## Limitations

- **Ground state only.** Excited states would need, for example, an orthogonality penalty or deflation.
- **One dimension.** Here the finite-difference reference is cheap and exact. The real interest of neural representations lies in higher dimensions and many-body problems, where no grid method is feasible.
- **Uniform sampling.** This becomes inefficient when $\psi$ is concentrated in a small region. Importance sampling from $|\psi|^2$ is the natural extension.
- **Tunnelling accuracy.** For high barriers, the tunnel splitting becomes exponentially small and the weights of the two wells become very sensitive to small energy errors. In the reference runs above the well weights agree with the reference to within 0.01 ($P(x<0) = 0.507$ vs 0.500, and 0.821 vs 0.826), but in earlier runs with different initial weights the symmetric double well gave $P(x<0)$ as far off as 0.54 at a similar 0.16 % energy error. Always compare with the finite-difference reference.
- **Seed dependence.** Results are bit-identical for a given seed and software version but differ slightly between seeds; rerunning with a few values of `--seed` shows how robust a result is.

---

## Possible extensions

- Excited states and the tunnel splitting from a network trained on the first excited state
- Importance sampling (variational Monte Carlo with Metropolis sampling)
- Two- and three-dimensional potentials and few-body systems
- Real-time dynamics with time-dependent variational methods
- Reliability diagnostics, such as the loss-landscape curvature at convergence and its relation to the energy error

---

## Version history

- **v1.0.0** — Rewritten solver (`tise_variational_nn.py`): dimensionless units, learnable Gaussian envelope, finite-difference and analytical benchmarks, run logs, publication-quality figures, full seeding with deterministic TensorFlow ops, and reproducible reference results for all three potentials. Replaces the earlier Jupyter notebook (which worked in SI units in single precision); the notebook remains available in the Git history.

---

## Citation

If you use this code, please cite it. GitHub's **"Cite this repository"** button (from [`CITATION.cff`](CITATION.cff)) gives APA and BibTeX entries, and the code is archived on Zenodo with the DOI [10.5281/zenodo.24660696](https://doi.org/10.5281/zenodo.24660696) (this DOI always resolves to the latest version).

```bibtex
@software{pathak_tise_vmcnn,
  author  = {Pathak, Shaswat},
  title   = {Variational Neural-Network Solver for the 1D Schrödinger Equation (PINN / VMCNN)},
  year    = {2026},
  version = {1.0.0},
  doi     = {10.5281/zenodo.24660696},
  url     = {https://doi.org/10.5281/zenodo.24660696}
}
```

---

## References

1. I. E. Lagaris, A. Likas and D. I. Fotiadis, "Artificial neural network methods in quantum mechanics", *Computer Physics Communications* **104**, 1–14 (1997).
2. H. Cartarius, D. Haag, D. Dast and G. Wunner, "Nonlinear Schrödinger equation for a $\mathcal{PT}$-symmetric delta-function double well", *Journal of Physics A: Mathematical and Theoretical* **45**, 444008 (2012). [doi:10.1088/1751-8113/45/44/444008](https://doi.org/10.1088/1751-8113/45/44/444008)
3. G. Carleo and M. Troyer, "Solving the quantum many-body problem with artificial neural networks", *Science* **355**, 602–606 (2017).
4. M. Raissi, "Deep hidden physics models: Deep learning of nonlinear partial differential equations", *Journal of Machine Learning Research* **19**(25), 1–24 (2018). [jmlr.org/papers/v19/18-046](https://www.jmlr.org/papers/v19/18-046.html)
5. M. Raissi, P. Perdikaris and G. E. Karniadakis, "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations", *Journal of Computational Physics* **378**, 686–707 (2019).
6. J. Hermann, Z. Schätzle and F. Noé, "Deep-neural-network solution of the electronic Schrödinger equation", *Nature Chemistry* **12**, 891–897 (2020).
7. J.-C. Pu, J. Li and Y. Chen, "Soliton, breather, and rogue wave solutions for solving the nonlinear Schrödinger equation using a deep learning method with physical constraints", *Chinese Physics B* **30**, 060202 (2021). [doi:10.1088/1674-1056/abd7e3](https://doi.org/10.1088/1674-1056/abd7e3)
8. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018) — variational principle and the harmonic oscillator.

---

## License and contact

Released under the [MIT License](LICENSE): you may use, modify and redistribute the code, provided the copyright notice is kept. Please cite it if you use it in your work.

Questions, bug reports and collaborations are welcome: open an issue or write to **shaswatpathak.qm.researcher@gmail.com**.
