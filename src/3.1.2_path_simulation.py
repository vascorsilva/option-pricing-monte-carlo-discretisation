
# Importing Libraries
import pandas as pd
import numpy as np
#from scipy.stats import norm
#from tabulate import tabulate
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "cmr10"   # Computer Modern Roman
})

# Setting Parameters
rng = np.random.default_rng(16)
T = 1
n_steps = 52
n_paths = 5
S0 = 100
r = 0.05
sigma = 0.2
dt = T / n_steps
sqrt_dt = np.sqrt(dt)
Z = rng.standard_normal((n_steps, n_paths))
dW = sqrt_dt * Z

# Plotting Figure 2 - Discretisation Comparison
plt.figure(figsize=(12,8))
plt.suptitle('Figure 2 - Discritisation Comparison')


# (a) Euleru-Maruyama
ax1 = plt.subplot2grid((2,1), (0,0))

ax1.set_title('(a) Euler-Maruyama')
ax1.grid(True, alpha=0.3)
ax1.set_ylabel(r'Stock Price, $S$')
ax1.set_xticks([i for i in range(0, 16, 2)], ['']*8)
ax1.set_xlim([0, 15])
ax1.set_ylim([95, 115])
# Euler-Maruyama
S = np.empty((n_steps + 1, n_paths))
S[0, :] = S0
for n in range(n_steps):
    Sn = S[n, :]
    S[n+1, :] = Sn + r * Sn * dt + sigma * Sn * dW[n, :]
# Exact
inc = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
logS = np.vstack([
    np.full((1, n_paths), np.log(S0)),
    np.cumsum(inc, axis=0) + np.log(S0)
])
for i in range(n_paths):
    ax1.plot(S[:, i], alpha=0.6, color='#77A1D3', marker='o')
    ax1.plot(np.exp(logS)[:, i], alpha=0.7, color='#E684AE', marker='x')

# Annotation
textstr = (
    r"Euler-Maruyama: $S_{j+1} = S_j + r S_j \Delta t + \sigma S_j \Delta W_j$" "\n"
    r"Exact: $S_{j+1} = S_j \exp((r - 0.5\sigma^2)\Delta t + \sigma \sqrt{\Delta t}\,\phi_j)$"
)

ax1.text(
    0.02, 0.95, textstr, transform=ax1.transAxes,
    fontsize=11, verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
)

#ax1.set_xlim([0, 15])
#ax1.set_ylim([90, 130])

# (b) Milstein
rng = np.random.default_rng(seed=2)
T = 1
n_steps = 52
n_paths = 5
S0 = 100
r = 0.05
sigma = 0.2
dt = T / n_steps
sqrt_dt = np.sqrt(dt)
Z = rng.standard_normal((n_steps, n_paths))
dW = sqrt_dt * Z

ax2 = plt.subplot2grid((2, 1), (1, 0))
ax2.set_title('(b) Milstein')
ax2.grid(True, alpha=0.3)
ax2.set_ylabel(r'Stock Price, $S$')
ax2.set_xlabel(r'Steps, $j$')
ax2.set_xlim([0, 15])
ax2.set_ylim([80, 125])

S = np.empty((n_steps + 1, n_paths))
S[0, :] = S0
for n in range(n_steps):
    Sn = S[n, :]
    dWn = dW[n, :]
    S[n+1, :] = Sn + r * Sn * dt + sigma * Sn * dWn + 0.5 * sigma**2 * Sn * (dWn**2 - dt)

# Exact
inc = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
logS = np.vstack([
    np.full((1, n_paths), np.log(S0)),
    np.cumsum(inc, axis=0) + np.log(S0)
])

for i in range(n_paths):
    ax2.plot(S[:, i], alpha=0.6, color='#79CBCA', marker='o')
    ax2.plot(np.exp(logS)[:, i], alpha=0.7, color='#E684AE', marker='x')

plt.plot([], [], color='#77A1D3', label='Euler-Maruyama')
plt.plot([], [], color='#79CBCA', label='Milstein')
plt.plot([], [], color='#E684AE', label='Exact')

plt.legend(
    loc='upper center', 
    bbox_to_anchor=(0.5, -0.12),
    ncol=3,
    frameon=False
)

textstr = (
    r"Milstein: $S_{j+1} = S_j + r S_j \Delta t + \sigma S_j \Delta W_j + 0.5 \sigma^{2} S_j \left( (\Delta W_j)^{2} - \Delta t \right)$" "\n"
)

ax2.text(
    0.02, 0.95, textstr, transform=ax2.transAxes,
    fontsize=11, verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
)

#plt.savefig('Figures/fig2_discretisation_comparison.png')
plt.show()