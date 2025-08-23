# Solving-TISE-With-PINNs-and-VMCNN
This code allows the user to solve the Schrodinger equation with the help of deep learning for classical potentials. It is an efficient and faster way for solving the Schrodinger equation, which can be extended to understand multidimensional potentials or many-body physics. This repository implements a TensorFlow-based **Physics-Informed Neural Network (PINN)** (or Variational Monte Carlo Neural Network, VMCNN) to approximate the **ground-state wavefunction** and **energy eigenvalues** of quantum systems governed by the **time-independent Schrödinger equation**.

The model is trained by minimizing the energy expectation value subject to normalization, ensuring the learned wavefunction satisfies physical constraints.

![Figure](https://raw.githubusercontent.com/Shaswat-qm-researcher/Solving-TISE-With-PINNs-and-VMCNN/refs/heads/main/VMCNN%20framework.jpg)

**Note**: This implementation uses SI units throughout. All energies are in Joules, lengths in meters, and masses in kilograms as specified by the physical constants.

---

# Problem Statement

PINNS were implemented to solve the **time-independent Schrödinger equation**:

$$
\hat{H}\Psi(x) = E\Psi(x)
$$

with Hamiltonian:

$$
\hat{H} = -\frac{\hbar^2}{2m}\frac{d^2}{dx^2} + V(x)
$$

The goal is to approximate the **ground state wavefunction** $\Psi(x)$ and corresponding **energy eigenvalue** $E$ using a deep neural network trained by minimizing the **energy expectation functional**.

---
### Mathematical Formulation

#### Time-Independent Schrödinger Equation
The complete equation in one dimension:

$$\left[-\frac{\hbar^2}{2m}\frac{d^2}{dx^2} + V(x)\right]\psi(x) = E\psi(x)$$

#### Energy Expectation Value
The ground state energy is found by minimizing:

$$E = \frac{\langle\psi|\hat{H}|\psi\rangle}{\langle\psi|\psi\rangle} = \frac{\int_{-\infty}^{\infty} \psi^*(x)\hat{H}\psi(x)dx}{\int_{-\infty}^{\infty} |\psi(x)|^2dx}$$

#### Normalization Constraint
The wavefunction must satisfy:

$$\int_{-\infty}^{\infty} |\psi(x)|^2 dx = 1$$

#### Boundary Conditions
Physical wavefunctions must satisfy:

$$\lim_{x \to \pm\infty} \psi(x) = 0$$

---
# Potentials Analyzed with PINNS

### Harmonic Oscillator

**Equation:** 
$$V(x) = \frac{1}{2}m\omega^2x^2$$

**Parameters:**
- $\omega = 1.0 \times 10^{15}$ rad/s (angular frequency)

**Analytical Ground State Energy:**
$$E_0 = \frac{1}{2}\hbar\omega \approx 5.27 \times 10^{-20} \text{ J}$$

**Analytical Ground State Wavefunction:**
$$\psi_0(x) = \left(\frac{m\omega}{\pi\hbar}\right)^{1/4} \exp\left(-\frac{m\omega x^2}{2\hbar}\right)$$

### Double Well Potential

**Equation:** 
$$V(x) = ax^4 - bx^2$$

**Parameters:**
- $a$: Coefficient of $x^4$ term (controls well separation)
- $b$: Coefficient of $x^2$ term (controls well depth)

**Physical Interpretation:**
- Two symmetric potential minima
- Tunneling between wells possible
- Ground state typically symmetric

### Asymmetric Double Well

**Equation:** 
$$V(x) = a(x^2 - b^2)^2 + c(x - d)$$

**Parameters:**
- $a$: Controls well curvature
- $b$: Controls well separation
- $c$: Asymmetry parameter
- $d$: Well offset parameter

**Physical Interpretation:**
- Two wells with different depths
- Ground state localized in deeper well
- Asymmetry breaks left-right symmetry


## Wavefunction Approximation and Normalization Constraint
In quantum mechanics, a valid wavefunction $\Psi(x)$ must satisfy two essential requirements:

- Square Integrability – $\Psi(x)$ must vanish at infinity and be well-behaved over the entire domain.

- Normalization Condition – The total probability of finding a particle in space must equal unity:
$ \int∣\Psi(x)∣^2 dx=1$


The wavefunction is approximated using:

$$
\Psi(x) \approx e^{-x^2} f_\theta(x)
$$

where:
- $e^{-x^2}$ ensures exponential decay as $|x|\to\infty$, satisfying boundary conditions.  
- $f_\theta(x)$ is the neural network output parameterized by $\theta$, allowing flexible approximation of different quantum states.

### Normalization Constraint

To enforce normalization, the wavefunction must satisfy:

$$
\int_{-\infty}^{\infty} \left| \Psi(x) \right|^2 \, dx = 1
$$

Substituting the approximation

$$
\Psi(x) \approx e^{-x^2} f_\theta(x),
$$

the condition becomes

$$
\int_{-\infty}^{\infty} \left( e^{-x^2} f_\theta(x) \right)^2 \, dx = 1,
$$

or equivalently

$$
\int_{-\infty}^{\infty} e^{-2x^2} \, \big(f_\theta(x)\big)^2 \, dx = 1.
$$

This constraint guarantees that the learned wavefunction corresponds to a valid quantum probability distribution.


---

# Network Architecture

- **Input**: $(x_i, V(x_i))$ (Monte Carlo sampled from domain $[-5,5]$)  
- **Output**: Approximate wavefunction $\Psi(x)$  
- **Layers**:  
  - Dense(128, activation=`tanh`)  
  - Dense(64, activation=`tanh`)  
  - Dense(32, activation=`tanh`)  
  - Dense(1, activation=None)  

```python
class Wavefunction(tf.keras.Model):
    def __init__(self, num_hidden=128):
        super().__init__()
        self.layer1 = Dense(num_hidden, activation='tanh')      # 128 neurons
        self.layer2 = Dense(num_hidden/2, activation='tanh')    # 64 neurons  
        self.layer3 = Dense(num_hidden/4, activation='tanh')    # 32 neurons
        self.layer4 = Dense(1, activation=None)                 # 1 output
```
### Wavefunction Ansatz

To enforce proper boundary conditions:

$$\psi(x) = \exp(-x^2) \times \text{NN}(x)$$

where $\exp(-x^2)$ ensures $\psi(x) \to 0$ as $x \to \pm\infty$.

### Automatic Differentiation with GradientTape

**First derivative:**
$$\frac{\partial\psi}{\partial x} = \frac{d}{dx}\left[\exp(-x^2) \times \text{NN}(x)\right]$$

**Second derivative (for kinetic energy):**
$$\frac{\partial^2\psi}{\partial x^2} = \frac{d^2}{dx^2}\left[\exp(-x^2) \times \text{NN}(x)\right]$$

### Kinetic Energy Operator

$$\hat{T}\psi = -\frac{\hbar^2}{2m}\frac{\partial^2\psi}{\partial x^2} = -C_1 \frac{\partial^2\psi}{\partial x^2}$$

where $C_1 = \frac{\hbar^2}{2m}$


## Loss Function
The optimization target combines energy minimization with normalization:

The PINN minimizes the **Rayleigh quotient**:

$$
E[\Psi] = \frac{\int \Psi^*(x)\hat{H}\Psi(x)\,dx}{\int |\Psi(x)|^2 dx}
$$

with normalization penalty:

$$
\mathcal{L}_{PINN} = E[\Psi] + \lambda\left(\int |\Psi(x)|^2 dx - 1\right)^2
$$

where $\lambda = 0.1$ is the normalization penalty weight.

## Physical Constants

$$\hbar = 1.055 \times 10^{-34} \text{ J.s} \quad \text{(Reduced Planck constant)}$$
$$m_e = 9.109 \times 10^{-31} \text{ kg} \quad \text{(Electron mass)}$$
$$\omega = 1.0 \times 10^{15} \text{ rad/s} \quad \text{(Angular frequency)}$$

**Derived constants:**
$$C_1 = \frac{\hbar^2}{2m_e} = 6.086 \times 10^{-39} \text{ J.m}^2$$
$$C_2 = \frac{m_e\omega^2}{2} = 4.555 \times 10^{-1} \text{ J/m}^2$$


---

# Mathematical Background: 

## 1. Variational Principle
The **variational principle** guarantees that the ground state energy $E_0$ is the **minimum possible value** of the Rayleigh quotient.

### Proof Sketch:

1. Let $\{\phi_n\}$ be the complete set of eigenfunctions of $\hat{H}$ with eigenvalues $E_n$ such that:
   $$
   \hat{H}\phi_n = E_n \phi_n, \quad E_0 < E_1 < E_2 < \cdots
   $$

2. Expand any normalized trial wavefunction $\Psi(x)$ as:
   $$
   \Psi = \sum_{n=0}^\infty c_n \phi_n, \quad \sum |c_n|^2 = 1
   $$

3. The expectation value of energy is:
   $$
   E[\Psi] = \langle \Psi | \hat{H} | \Psi \rangle = \sum |c_n|^2 E_n
   $$

4. Since $E_0 \leq E_n$ for all $n$:
   $$
   E[\Psi] \geq E_0
   $$

Equality holds **only if** $\Psi$ is the ground state $\phi_0$.  
Thus, **minimizing $E[\Psi]$ guarantees convergence to the ground state.**

## 2.  Hermite Polynomials

For harmonic oscillator analytical solutions, the normalized wavefunctions are:

$$\psi_n(x) = \left(\frac{m\omega}{\pi\hbar}\right)^{1/4} \frac{1}{\sqrt{2^n n!}} H_n\left(\sqrt{\frac{m\omega}{\hbar}}x\right) \exp\left(-\frac{m\omega x^2}{2\hbar}\right)$$

where $H_n(x)$ are the Hermite polynomials.

## 3. Overlap Integral

To compare learned and analytical solutions:

$$\text{Overlap} = \left|\int_{-\infty}^{\infty} \psi_{\text{learned}}^*(x) \psi_{\text{analytical}}(x) dx\right|$$

## 4. Energy Functional Minimization

The variational principle states that:

$$E_0 \leq \frac{\langle\psi|\hat{H}|\psi\rangle}{\langle\psi|\psi\rangle}$$

with equality when $\psi = \psi_0$ (true ground state).

---

# Implementation Details

- **Frameworks**: TensorFlow, TensorFlow Addons, NumPy, Matplotlib  
- **Optimizer**: AdamW with exponential learning rate decay  
- **Training strategy**: Monte Carlo sampling over $[-5,5]$  
- **Loss function**: Energy functional + normalization penalty  
- **Stopping condition**: Early stop if energy converges within tolerance ($<10^{-5}$)  
- **Epochs**: up to 500  
- **Batch size**: 256  
- **Output directory**: `~/USER_SPECIFIED_DIRECTORY/`  

##  Requirements

```bash
tensorflow>=2.8.0
tensorflow-addons>=0.15.0
numpy>=1.21.0
matplotlib>=3.5.0
```

## Code Structure

```
├── Constants Definition (ℏ, m, ω)
├── Potential Energy Functions V(x)
├── Neural Network Architecture
├── Wavefunction Computation ψ(x)
├── Derivatives (∂ψ/∂x, ∂²ψ/∂x²)
├── Hamiltonian Operator Ĥ
├── Training Loop (Energy Minimization)
└── Visualization (Matplotlib plots)
```

### Interactive Setup

1. **Choose potential type:**
   - `harmonic`: Simple harmonic oscillator
   - `double_well`: Symmetric double well
   - `asymmetric_double_well`: Asymmetric double well

2. **Enter parameters** (for non-harmonic potentials)

3. **Specify save name** for output graphs
---
### Training Parameters

```python
num_epochs = 500           # Training iterations
batch_size = 256          # Mini-batch size
num_samples = 10000       # Training points
learning_rate = 1e-3      # Initial learning rate
tolerance = 1e-5          # Convergence criterion
```

## Output Files

The code automatically generates several visualization plots in `~/USER_SPECIFIED_DIRECTORY`:

1. **`*_input_samples.jpg`**: Monte Carlo sampling points
2. **`*_energy_convergence.jpg`**: Training energy vs epochs
3. **`*_wavefunction.jpg`**: Learned wavefunction $\psi(x)$
4. **`*_potential_vs_PDF.jpg`**: Potential $V(x)$ vs probability density $|\psi(x)|^2$
5. **`*_potential.jpg`**: Potential function visualization for **comparison with analytical solution** (for harmonic oscillator)  

##  Key Features

### Physics-Informed Loss

- **Energy minimization**: Variational principle
- **Normalization constraint**: Probabilistic interpretation
- **Automatic differentiation**: Exact derivatives

### Numerical Stability

- **Exponential decay**: Built-in boundary conditions
- **Adaptive learning rate**: Exponential decay schedule
- **Weight decay**: L2 regularization (AdamW optimizer)

### Monte Carlo Integration

- **Random sampling**: 10,000 uniformly distributed points
- **Domain**: $x \in [-5, 5]$ (sufficient for ground states)
- **Batch processing**: Memory-efficient training

## Expected Results

- **Energy Convergence During Training** – Evolution of $E[\Psi]$ per epoch  
- **Wavefunction after Energy Minimization** – Neural network solution  
- **Potential vs Probability Density** – $V(x)$ vs $|\Psi(x)|^2$  
- **Asymmetric Double-Well Example** – Correct localization and probability density  



### Harmonic Oscillator

- **Convergence**: ~50-100 epochs
- **Final Energy**: $\sim 5.27 \times 10^{-20}$ J (analytical value)
- **Wavefunction**: Gaussian-like, centered at $x=0$
- **Overlap with analytical**: >99%

### Double Well

- **Convergence**: ~200-500 epochs
- **Ground State**: Symmetric about $x=0$
- **Energy**: Depends on parameters $a$, $b$

### Asymmetric Double Well

- **Convergence**: ~300-500 epochs
- **Ground State**: Localized in deeper well
- **Asymmetric probability distribution**

## Monitoring Training

### Energy Convergence

Watch for:
- Monotonic decrease in energy
- Plateau indicating convergence
- Early stopping when $|E_{\text{new}} - E_{\text{old}}| < \text{tolerance}$

### Wavefunction Quality

Check for:
- Smooth, continuous function
- Proper boundary behavior ($\to 0$ at $\pm\infty$)
- Physical symmetries (where expected)

## ⚙️ Customization

### Modify Neural Network

```python
wavefunction = Wavefunction(num_hidden=256)  # Increase complexity
```

### Add New Potentials

```python
def V(x, potential_type="custom"):
    if potential_type == "custom":
        return your_potential_function(x)
```

### Adjust Training Domain

```python
x_samples = np.random.uniform(low=-10.0, high=10.0, size=(num_samples, 1))
```

## Troubleshooting

### Common Issues

**Energy not converging:**
- Increase `num_epochs`
- Decrease learning rate
- Check potential parameters

**Wavefunction looks wrong:**
- Verify potential function
- Check boundary conditions
- Increase network size

**Training unstable:**
- Reduce learning rate
- Increase batch size
- Add more regularization

### Performance Tips

- Use GPU acceleration: `with tf.device('/GPU:0'):`
- Increase batch size for faster training
- Use mixed precision for large networks

## Theory References

1. **Variational Principle**: Energy minimization finds ground state
2. **PINN Methodology**: Physics-informed neural networks
3. **Quantum Mechanics**: Schrödinger equation solutions
4. **Numerical Analysis**: Monte Carlo integration methods

---
## Usage and Access  

This code demonstrates:  
- **Quantum mechanics** principles in practice  
- **Deep learning** for scientific computing  
- **Physics-informed** machine learning  
- **Variational methods** in quantum physics  
- **Automatic differentiation** applications  

## Contributing  

To use or extend this code, please contact me first via email:  
📧 **shaswatpathak.qm.researcher@gmail.com**  

Possible extensions include:  
- Adding new potential functions  
- Implementing excited states  
- Adding 2D/3D capabilities  
- Optimizing neural network architecture  

---
