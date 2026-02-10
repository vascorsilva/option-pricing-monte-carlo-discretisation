# Importing Libaries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt # https://uigradients.com/#Hazel
plt.rcParams.update({
    "font.family": "cmr10" # Overleaf font
})

from utils import *

# Setting Parameters
S0 = 100
r = 0.05
K = 100
sigma = 0.2
T = 1

# Monte Carlo Parameters
simulation_list = [1000, 5000, 10000, 50000, 100000]
N = 252
schemes = ['exact']
payoffs = ['european call', 'european put', 'binary call', 'binary put']

# Testing for range of M
results = []

for M in simulation_list:
    print(f'\n\033[1;36mM = {M:,}\033[0m')
    for payoff in payoffs:
        ST = simulate_gbm(
            S0=S0,
            r=r,
            sigma=sigma, 
            T=T, 
            n_steps=N,
            n_paths=M,
            scheme='exact',
            return_paths=False,
            rng=make_rng(1))
        
        price, se, ci = mc_estimate(
            ST=ST,
            K=K,
            r=r,
            T=T,
            payoff=payoff
        )

        results.append({
            'M': M,
            'Payoff': payoff,
            'MC Price': price,
            'SE': se,
            '95% Half-Width': 0.5*(ci[1]-ci[0])
        })

df = pd.DataFrame(results)

#print(df) # TODO: pivot tbale and print average standard err p/M https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.pivot.html

df_pivot = df.pivot(index='M', columns='Payoff', values='MC Price')
df_pivot['Mean SE'] = df.groupby('M')['SE'].mean().values

##########


# Table 6 - MC Estimates for different M
print(f'\n\033[4;32MC Price ± Half-Width\033[0m\n')
table = []
for M in simulation_list:
    row = df[df['M'] == M]
    line = f'{M:>7,}  |  '
    for payoff in payoffs:
        rsel = row[row['Payoff'] == payoff]
        if not rsel.empty:
            price = rsel['MC Price'].values[0]
            hw = rsel['95% Half-Width'].values[0]
            line += f'{price:>7.4f}±{hw:>5.4f}  |  '
    mean_se = row['SE'].mean()
    line += f'Mean SE = {mean_se:>7.5f}'
    table.append(line)

for line in table:
    print(line)

# PLotting FIgure 5 - Refrences vs exact SE across different M
df_call = df[df['Payoff'] == 'european call']
M_vals = np.array(simulation_list)
c_ref = df_call['SE'].iloc[0] * np.sqrt(M_vals[0])

plt.figure(figsize=(6, 4))
plt.loglog(M_vals, df_call['SE'], 'o-', color='#E684AE', label='Empirical SE (Exact)')
plt.loglog(M_vals, c_ref / np.sqrt(M_vals), '--', color='gray', label=r'$1/\sqrt{M}$ reference')

plt.xlabel(r'Number of paths, $M$')
plt.ylabel('Standard Error (SE)')
plt.title(r'Figure 5 - SE scaling with $M$ — European Call')
plt.legend()
plt.grid(True, which='both', ls='--', alpha=0.6)
plt.tight_layout()
#plt.savefig('Figures/fig5_variance_scaling_exact.png')
plt.show()
