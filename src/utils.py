# Importing Libraries
import numpy as np
import pandas as pd
from typing import Optional, Literal, Tuple
from scipy.stats import norm

# Random Number Generator
def make_rng(seed: Optional[int] = None) -> np.random.Generator:
    return np.random.default_rng(seed)

# Brownian Increments 
def brownian_increments(rng: np.random.Generator, n_steps: int, n_paths: int, dt: float) -> np.ndarray:
    Z = rng.standard_normal((n_steps, n_paths))
    return np.sqrt(dt) * Z

# Geometric Brownian Motion Simulator With Preset Increments
def simulate_gbm_with_increments(
    S0, r, sigma, T, dW_steps, scheme='em'
):
    n_steps, n_paths = dW_steps.shape
    dt = T / n_steps
    S = np.full(n_paths, S0, dtype=float)

    if scheme == 'exact':
        WT = dW_steps.sum(axis=0)  # total Brownian increment
        muT = (r - 0.5*sigma**2) * T
        sigT = sigma
        return S0 * np.exp(muT + sigT * WT)  # WT ~ N(0, T) already

    elif scheme == 'em':
        for n in range(n_steps):
            dWn = dW_steps[n, :]
            S = S + r*S*dt + sigma*S*dWn
        return S

    elif scheme == 'milstein':
        for n in range(n_steps):
            dWn = dW_steps[n, :]
            S = S + r*S*dt + sigma*S*dWn + 0.5*sigma**2*S*(dWn**2 - dt)
        return S

    else:
        raise ValueError("scheme must be 'em', 'milstein', or 'exact'")

def simulate_gbm(
    S0: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: Optional[int],
    n_paths: int,
    scheme: Literal['em','milstein','exact'] = 'em',
    return_paths: bool = False,
    rng: Optional[np.random.Generator] = None,
    dW_steps: Optional[np.ndarray] = None 
) -> np.ndarray:
    
    if rng is None:
        rng = make_rng()

    scheme = scheme.lower()

    # Determine whether we need time-stepping
    needs_steps = (scheme in {'em', 'milstein'}) or (scheme == 'exact' and return_paths)

    # Validate Number of steps
    if needs_steps and n_steps is None:
        raise ValueError("n_steps must be provided.")

    if needs_steps:
        dt = T / n_steps

        # Use provided increments if available; otherwise sample
        if dW_steps is not None:
            if dW_steps.shape[0] != n_steps:
                raise ValueError(f"dW_steps must have shape (n_steps, n_paths).")
            dW = dW_steps
        else:
            dW = brownian_increments(rng, n_steps, n_paths, dt)  # (n_steps, n_paths)

        
    else:
        dt = None

    # ---- Simulation per scheme ----
    if scheme == 'em':
        if return_paths:
            S = np.empty((n_steps + 1, n_paths))
            S[0, :] = S0
            for n in range(n_steps):
                Sn = S[n, :]
                dWn = dW[n, :]
                S[n+1, :] = Sn + r*Sn*dt + sigma*Sn*dWn
            return S
        else:
            S_curr = np.full(n_paths, S0, dtype=float)
            for n in range(n_steps):
                dWn = dW[n, :]
                S_curr = S_curr + r*S_curr*dt + sigma*S_curr*dWn
            return S_curr

    elif scheme == 'milstein':
        if return_paths:
            S = np.empty((n_steps + 1, n_paths))
            S[0, :] = S0
            for n in range(n_steps):
                Sn  = S[n, :]
                dWn = dW[n, :]
                S[n+1, :] = Sn + r*Sn*dt + sigma*Sn*dWn + 0.5*sigma**2*Sn*(dWn**2 - dt)
            return S
        else:
            S_curr = np.full(n_paths, S0, dtype=float)
            for n in range(n_steps):
                dWn = dW[n, :]
                S_curr = S_curr + r*S_curr*dt + sigma*S_curr*dWn + 0.5*sigma**2*S_curr*(dWn**2 - dt)
            return S_curr

    elif scheme == 'exact':
        if return_paths:          
            inc = (r - 0.5*sigma**2) * dt + sigma * dW
            logS = np.vstack([
                np.full((1, n_paths), np.log(S0)),
                np.cumsum(inc, axis=0) + np.log(S0)
            ])
            return np.exp(logS)
        else:
            if dW_steps is not None:
                WT = dW_steps.sum(axis=0)
            else:
                WT = np.sqrt(T) * rng.standard_normal(n_paths)

            muT = (r - 0.5*sigma**2) * T
            return S0 * np.exp(muT + sigma * WT)

    else:
        raise ValueError("scheme must be 'em', 'milstein', or 'exact'.")

# European Call Payoff
def payoff_call(ST: np.ndarray, K: float) -> np.ndarray:
    return np.maximum(ST - K, 0.0)

# European Put Payoff
def payoff_put(ST: np.ndarray, K: float) -> np.ndarray:
    return np.maximum(K - ST, 0.0)

# Binary Call Payoff
def payoff_binary_call(ST: np.ndarray, K: float) -> np.ndarray:
    return (ST > K).astype(float)

# Binary Put Payoff
def payoff_binary_put(ST: np.ndarray, K: float) -> np.ndarray:
    return (ST <= K).astype(float)

# Black Scholes Closed Form Price
def black_scholes_price(
    S: float, K: float, T: float, r: float, sigma: float,
    option_type: Literal['european call','european put','binary call','binary put'] = 'european call') -> float:
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma must be positive.")
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == 'european call':
        return S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
    if option_type == 'european put':
        return K * np.exp(-r*T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    if option_type == 'binary call':
        return float(np.exp(-r*T) * norm.cdf(d2))
    if option_type == 'binary put':
        return float(np.exp(-r*T) * norm.cdf(-d2))
    raise ValueError("Bad option_type")

# Monte Carlo Estimator
def mc_estimate(
    ST: np.ndarray,
    K: float,
    r: float,
    T: float,
    payoff: Literal['european call','european put','binary call','binary put']) -> Tuple[float, float, Tuple[float,float]]:
    if payoff == 'european call':
        pay = payoff_call(ST, K)
    elif payoff == 'european put':
        pay = payoff_put(ST, K)
    elif payoff == 'binary call':
        pay = payoff_binary_call(ST, K)
    elif payoff == 'binary put':
        pay = payoff_binary_put(ST, K)
    else:
        raise ValueError("bad payoff")
    disc = np.exp(-r*T) * pay
    price = disc.mean()
    se    = disc.std(ddof=1) / np.sqrt(disc.size)
    ci    = (price - 1.96*se, price + 1.96*se)
    return float(price), float(se), (float(ci[0]), float(ci[1]))