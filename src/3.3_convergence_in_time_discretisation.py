# Importing Libraries
import numpy as np
import matplotlib.pyplot as plt # https://uigradients.com/#Hazel
plt.rcParams.update({
    "font.family": "cmr10" # Overleaf font
})

from utils import *

# Setting Option Parameters
S0 = 100
K = 100
r = 0.05
sigma = 0.2
T = 1

# Monte Carlo Parameters
M = 10000
steps_list = [1, 4, 12, 52, 252]
schemes = ['em', 'milstein']
payoff = 'european call'

# Black Scholes Closed Form Benchark
V_bs = black_scholes_price(S0, K, T, r, sigma, payoff)
print(f"Black–Scholes (analytical): {V_bs:.6f}")

# Testing for range of N
results = []

for n_steps in steps_list:
    dt = T / n_steps
    rng = np.random.default_rng(6)
    dW_shared = np.sqrt(dt) * rng.standard_normal((n_steps, M))  # shared increments

    row = {'n_steps': n_steps}

    for scheme in schemes:
        ST = simulate_gbm(S0=S0, r=r, sigma=sigma, T=T, dW_steps=dW_shared, scheme=scheme, n_paths=M, n_steps=n_steps)
        price, se, ci = mc_estimate(ST, K, r, T, payoff)
        abs_err = abs(price - V_bs)

        row[f'{scheme}_price'] = price
        row[f'{scheme}_se'] = se
        row[f'{scheme}_abs_err'] = abs_err

    results.append(row)


n_steps_arr = np.array([r['n_steps'] for r in results])
em_err = np.array([r['em_abs_err'] for r in results])
mil_err = np.array([r['milstein_abs_err'] for r in results])


# Figure 4 - Convergence for European Call
plt.figure(figsize=(6,4))

plt.loglog(n_steps_arr, em_err, 'o-', label='Euler-Maruyam', c='#77A1D3')
plt.loglog(n_steps_arr, mil_err, 's-', label='Milstein', c='#79CBCA')
plt.xlabel(r'Steps per year, $N$')
plt.ylabel(r'Absolut Error, $\varepsilon_{\text{abs}}$')
plt.title('Figure 4 - Convergence for European call')
plt.grid(True, which='both', ls='--', alpha=0.6)
plt.legend()

#plt.savefig('Figures/fig4_convergences.png')
plt.show()

# Results Table 5 - Cpmvergence of MC price Estimates
df = pd.DataFrame(results)
df = df[['n_steps', 'em_price', 'milstein_price', 'em_abs_err', 'milstein_abs_err']]
print(df.to_string(index=False, float_format='{:.6f}'.format))
