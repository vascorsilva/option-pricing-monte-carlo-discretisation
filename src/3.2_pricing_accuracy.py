# Importing Libraries
from utils import *

# Setting Option Parameters
S0 = 100
K = 100
r = 0.05
sigma = 0.2
T = 1

# Setting Monte Carlo Parameters
n_steps = 52 
n_paths = 10000
rng = make_rng(42)
dt = T / n_steps

dW_shared = rng.normal(0.0, np.sqrt(dt), size=(n_steps, n_paths))


# Closed Form
payoffs = ['european call', 'european put', 'binary call', 'binary put']
cf_results = dict()

for option_type in payoffs:
    V0 = black_scholes_price(
        S=S0,
        K=K,
        T=T,
        r=r,
        sigma=sigma,
        option_type=option_type
    )
    
    cf_results[option_type] = V0

# Table 4 - MC option prices
schemes = ['em', 'milstein', 'exact']
nm_results = dict()

for scheme in schemes:  
    print(f"\n\033[4;32m{scheme}\033[0m")

    for payoff in payoffs:
        values = []
        
        # Simulating Underlying at time T
        ST = simulate_gbm(
            S0=S0,
            r=r,
            sigma=sigma,
            T=T,
            n_steps=n_steps,
            n_paths=n_paths,
            scheme=scheme,
            return_paths=False,
            rng=rng,
            dW_steps=dW_shared)
        
    
        # Estimating Option price
        V0 = mc_estimate(
            ST=ST,
            K=K,
            r=r,
            T=T,
            payoff=payoff   
        )

        # Margin of Error
        me = (V0[2][1] - V0[2][0]) / 2

        print(f"{payoff:<13}:{V0[0]:>10.3f} ±{me:>.3f}")

print()
print('\n\033[4;32mClosed Form\033[0m')
for payoff in payoffs:
    print(payoff, ' ', round(cf_results[payoff], 3))