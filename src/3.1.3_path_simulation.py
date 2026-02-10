# Importing Libraries
import matplotlib.pyplot as plt
import scipy.stats as st
from utils import *

plt.rcParams.update({
    "font.family": "cmr10" # Overleaf font
})

# Setting Option Parameters
S0 = 100
r = 0.05
sigma = 0.2
T = 1

# Setting Monte Carlo Parameters
n_steps = 52 # Trading Days = 252, Weeks = 52
n_paths = 10000
rng = make_rng(42)
dt = T / n_steps

dW_shared = rng.normal(0.0, np.sqrt(dt), size=(n_steps, n_paths))

schemes = ['em', 'milstein', 'exact']
ST_data = dict()

print(f'\nN = {n_steps}')
print(f'M = {n_paths}')

for scheme in schemes:  
    print(f"\n\033[4;32m{scheme}\033[0m")

    ST = simulate_gbm(
        S0=S0,
        r=r,
        sigma=sigma,
        T=T,
        n_steps=n_steps,
        n_paths=n_paths,
        scheme=scheme,
        rng=rng,
        dW_steps=dW_shared)

    print('mean: ', ST.mean())
    print('std : ', ST.std(ddof=1))

    ST_data[scheme] = ST

# Table 3 - Simulated vs. Theoretical Statistics
print(f"\n\033[4;32mtheoretical\033[0m")
mean_theory = S0 * np.exp(r * T)
var_theory = (S0**2) * np.exp(2*r*T) * (np.exp(sigma**2 * T) - 1)
std_theory = np.sqrt(var_theory)
print('mean: ', mean_theory)
print('std : ', std_theory)

# Figure 3 - Terminal Stock Price Distribution
fig = plt.figure(figsize=(8, 4))

ax1 = plt.subplot2grid((1, 2), (0, 0))
ax1.set_title('(a) Euler-Maruyama')
ax1.grid(alpha=0.4)
ax1.hist(ST_data['em'], bins=50, density=True, color='#77A1D3')

x = np.linspace(min(ST_data['em']), max(ST_data['em']), 200)
pdf = st.lognorm(s=sigma*np.sqrt(T), scale=S0*np.exp((r-0.5*sigma**2)*T)).pdf(x)
ax1.plot(x, pdf, color='#E684AE', linestyle='--')

ax2 = plt.subplot2grid((1, 2), (0, 1))
ax2.set_title('(b) Milstein')
ax2.grid(alpha=0.4)
ax2.hist(ST_data['milstein'], bins=50, density=True, color='#79CBCA')
ax2.tick_params(axis='y', which='both', left=False, labelleft=False)

x = np.linspace(min(ST_data['milstein']), max(ST_data['milstein']), 200)
pdf = st.lognorm(s=sigma*np.sqrt(T), scale=S0*np.exp((r-0.5*sigma**2)*T)).pdf(x)
ax2.plot(x, pdf, color='#E684AE', linestyle='--', label='Lognromal PDF')
ax2.legend(loc='upper right', fontsize=11)

plt.suptitle('Figure 3 - Terminal Stock Price Distribution')
fig.supxlabel(r'Terminal Stock Price $S_{T}$', fontsize=11, y=-0.001)
fig.supylabel("Probability Density", fontsize=11)
plt.subplots_adjust(wspace=0)

#plt.savefig('Figures/fig3_terminal_price_distribution.png')
plt.show()