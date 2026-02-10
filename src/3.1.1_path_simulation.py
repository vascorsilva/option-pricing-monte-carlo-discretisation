# Importing Libraries
from typing import Literal

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt # https://uigradients.com/#Hazel
plt.rcParams.update({
    "font.family": "cmr10" # Overleaf font
})

from utils import *

# Setting Option Parameters
S0 = 100
r = 0.05
sigma = 0.2
T = 1

# Setting Monte Carlo Parameters
n_steps = 52 # Trading Days = 252, Weeks = 52
n_paths = 200
rng = make_rng(42)
dt = T / n_steps
dW_shared = brownian_increments(rng=rng, n_steps=n_steps, n_paths=n_paths, dt=dt)


# Figure 1 - Generating Risk Neutral Random Walks
em_S = simulate_gbm(
    S0=S0,
    r=r,
    sigma=sigma,
    T=T,
    n_steps=n_steps,
    n_paths=n_paths,
    scheme='em',
    return_paths=True,
    rng=rng)

milstein_S = simulate_gbm(
    S0=S0,
    r=r,
    sigma=sigma,
    T=T,
    n_steps=n_steps,
    n_paths=n_paths,
    scheme='milstein',
    return_paths=True,
    rng=rng)

exact_S = simulate_gbm(
    S0=S0,
    r=r,
    sigma=sigma,
    T=T,
    n_steps=n_steps,
    n_paths=n_paths,
    scheme='exact',
    return_paths=True,
    rng=rng)

# Plotting Figure 1
fig = plt.figure(figsize=(6, 8))

ax1 = plt.subplot2grid((3, 1), (0, 0))
ax1.plot(em_S, c='#77A1D3', alpha=0.4)
ax1.set_title('(a) Euler-Maruyama')
ax1.set_xlabel(r'Time steps, $j$')
ax1.set_ylabel(r'Stock Price, $S$')
ax1.grid(True, alpha=0.6)

ax2 = plt.subplot2grid((3, 1), (1, 0))
ax2.plot(milstein_S, c='#79CBCA', alpha=0.4)
ax2.set_title('(b) Milstein')
ax2.set_xlabel(r'Time steps, $j$')
ax2.set_ylabel(r'Strik Price, $S$')
ax2.grid(True, alpha=0.6)

ax3 = plt.subplot2grid((3, 1), (2, 0))
ax3.plot(exact_S, c='#E684AE', alpha=0.4)
ax3.set_title('(c) Exact')
ax3.set_xlabel(r'Time Step, $j$')
ax3.set_ylabel(r'Stock Price, $S$')
ax3.grid(True, alpha=0.6)

fig.suptitle('Figure 1 - Risk Neutral GBM Simulations')
plt.tight_layout()
#plt.savefig('Figures/fig1_path_simulation.png')
plt.show()