# ==============================================================
# Common Master Equation Pruning
# Target: Find common structure with up to 4 terms for Pair (3 power + 1 exp), 
#         Density with dominant term retained + one additional power + exp (up to 3 terms), 
#         up to 3 terms for Embed, that works across ALL metals with RMSE < 1 meV
#         Uses only basis functions available in CSV
# ==============================================================

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import matplotlib.pyplot as plt
import re
from itertools import combinations

# ---------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------
def mae(y, yhat):
    return np.mean(np.abs(y - yhat))

def rmse(y, yhat):
    """Root Mean Square Error"""
    return np.sqrt(np.mean((y - yhat)**2))

    
# ---------------------------------------------------------------
# Extract basis functions from CSV
# ---------------------------------------------------------------
def extract_basis_from_csv(csv_path):
    """Extract unique basis functions (powers) from CSV equations."""
    df = pd.read_csv(csv_path)
    
    pair_powers = set()
    dens_powers = set()
    embed_powers = set()
    
    for _, row in df.iterrows():
        pair_str = str(row['Pair'])
        dens_str = str(row['Density'])
        embed_str = str(row['Embed'])
        
        # Extract powers from Pair: r**N or r**N.0
        pair_matches = re.findall(r'r\*\*(\d+(?:\.\d+)?)', pair_str)
        for p in pair_matches:
            pair_powers.add(float(p))
        
        # Extract powers from Density: r**N or r**N.0
        dens_matches = re.findall(r'r\*\*(\d+(?:\.\d+)?)', dens_str)
        for p in dens_matches:
            dens_powers.add(float(p))
        
        # Extract powers from Embed: rho**N or rho**N.0 or rho**0.5
        embed_matches = re.findall(r'rho\*\*(\d+(?:\.\d+)?)', embed_str)
        for p in embed_matches:
            embed_powers.add(float(p))
        # Also check for sqrt(rho) which is rho**0.5
        if 'sqrt(rho)' in embed_str or 'rho**0.5' in embed_str:
            embed_powers.add(0.5)
    
    # Convert to sorted lists (integers where applicable)
    pair_powers_list = sorted([int(p) if p == int(p) else p for p in pair_powers], reverse=True)
    dens_powers_list = sorted([int(p) if p == int(p) else p for p in dens_powers], reverse=True)
    embed_powers_list = sorted([p for p in embed_powers])
    
    return pair_powers_list, dens_powers_list, embed_powers_list

    
# ---------------------------------------------------------------
# Find most dominant density term from CSV
# ---------------------------------------------------------------
def find_dominant_density_term(csv_path):
    """Find the most dominant density power term across all elements in CSV.
    Returns the power (e.g., 8, 7, 6, or 5) that has the largest average coefficient magnitude."""
    df = pd.read_csv(csv_path)
    
    power_coeffs = {}
    
    for _, row in df.iterrows():
        dens_str = str(row['Density'])
        element = row['Element']
        
        # Extract all terms with their coefficients: pattern is "coeff/r**power" - handle both positive and negative coefficients
        matches = re.findall(r'([+-]?\d+\.?\d*(?:[eE][+-]?\d+)?)\s*/\s*r\*\*(\d+(?:\.\d+)?)', dens_str)
        
        for coeff_str, power_str in matches:
            power = float(power_str)
            try:
                coeff = abs(float(coeff_str))  # Use absolute value to measure dominance
                if power not in power_coeffs:
                    power_coeffs[power] = []
                power_coeffs[power].append(coeff)
            except:
                continue
    
    avg_coeffs = {power: np.mean(coeffs) for power, coeffs in power_coeffs.items()}
    
    if len(avg_coeffs) == 0:
        return None
    
    dominant_power = max(avg_coeffs.items(), key=lambda x: x[1])[0]
    
    print(f"Density term coefficients (average magnitude):")
    for power in sorted(avg_coeffs.keys(), reverse=True):
        print(f"  r**{int(power) if power == int(power) else power}: {avg_coeffs[power]:.6f}")
    print(f"\nMost dominant density term: r**{int(dominant_power) if dominant_power == int(dominant_power) else dominant_power}")
    
    return int(dominant_power) if dominant_power == int(dominant_power) else dominant_power

# ---------------------------------------------------------------
# Load equations from CSV (including Embed)
# ---------------------------------------------------------------
def load_equations_from_csv(csv_path):
    """Load EAM equations from CSV and return as callable functions."""
    df = pd.read_csv(csv_path)
    equations = {}
    
    for _, row in df.iterrows():
        element = row['Element']
        pair_str = row['Pair']
        dens_str = row['Density']
        embed_str = row['Embed']
        r_min = row['r_min']
        rcut = row['rcut']
        
        # Replace exp( with np.exp(
        pair_str = re.sub(r'(?<![A-Za-z0-9_])exp\(', 'np.exp(', pair_str)
        dens_str = re.sub(r'(?<![A-Za-z0-9_])exp\(', 'np.exp(', dens_str)
        # Handle rho**0.5 -> np.sqrt(rho) and keep other rho powers as-is
        embed_str = re.sub(r'rho\*\*0\.5', 'np.sqrt(rho)', embed_str)
        
        # Create callable functions (CSV uses 'r' as variable name)
        local_vars = {'np': np}
        exec(f"def pair_full(r): return {pair_str}", local_vars, local_vars)
        exec(f"def dens_full(r): return {dens_str}", local_vars, local_vars)
        exec(f"def embed_full(rho): return {embed_str}", local_vars, local_vars)
        
        equations[element] = {
            'pair': local_vars['pair_full'],
            'density': local_vars['dens_full'],
            'embed': local_vars['embed_full'],
            'r_min': r_min,
            'rcut': rcut
        }
    
    return equations

import argparse, os
_here = os.path.dirname(os.path.abspath(__file__))
_ap = argparse.ArgumentParser(description="Greedy pruning of the per-metal symbolic equations to one common (FM) form.")
_ap.add_argument("--equations", default=os.path.join(_here, "SymbR_equations.csv"),
                 help="input csv with the per-metal equations (default: SymbR_equations.csv next to this script)")
_ap.add_argument("--out", default=os.path.join(_here, "pruning_output"),
                 help="folder for FM_equations.txt and <metal>_FM.png (default: pruning_output/ next to this script)")
_args = _ap.parse_args()
CSV_PATH = os.path.abspath(_args.equations)
os.makedirs(_args.out, exist_ok=True)
os.chdir(_args.out)
PAIR_BASIS, DENS_BASIS, EMBED_BASIS = extract_basis_from_csv(CSV_PATH)
print(f"Extracted Pair basis from CSV: {PAIR_BASIS}")
print(f"Extracted Density basis from CSV: {DENS_BASIS}")
print(f"Extracted Embed basis from CSV: {EMBED_BASIS}")

DOMINANT_DENS_TERM = find_dominant_density_term(CSV_PATH)

EQUATIONS = load_equations_from_csv(CSV_PATH)
print(f"Loaded equations for: {list(EQUATIONS.keys())}")


# ---------------------------------------------------------------
# Prepare data for all elements
# ---------------------------------------------------------------
def prepare_all_data(equations, n_points=2000):
    """Prepare r arrays and target values for all elements."""
    data = {}
    for elem, eq_data in equations.items():
        r_min = eq_data['r_min']
        rcut = eq_data['rcut']
        r = np.linspace(max(r_min, 1.5), rcut, n_points)
        
        try:
            y_pair = np.array([eq_data['pair'](ri) for ri in r])
            y_dens = np.array([eq_data['density'](ri) for ri in r])
            
            # For embed, we need density values - use density function output
            rho_vals = y_dens
            y_embed = np.array([eq_data['embed'](rho) for rho in rho_vals])
            
            # Filter out NaN/Inf
            valid_mask = np.isfinite(y_pair) & np.isfinite(y_dens) & np.isfinite(y_embed)
            r = r[valid_mask]
            y_pair = y_pair[valid_mask]
            y_dens = y_dens[valid_mask]
            y_embed = y_embed[valid_mask]
            
            if len(r) > 0:
                data[elem] = {
                    'r': r,
                    'y_pair': y_pair,
                    'y_dens': y_dens,
                    'y_embed': y_embed,
                    'rho': y_dens  # density values for embed function
                }
        except Exception as e:
            print(f"Error preparing data for {elem}: {e}")
            continue
    
    return data

# Prepare all data (will use N_POINTS from optimization config if defined)
try:
    n_pts = N_POINTS
except:
    n_pts = 2000
ALL_DATA = prepare_all_data(EQUATIONS, n_points=n_pts)
print(f"Prepared data for: {list(ALL_DATA.keys())} with {n_pts} points per element")

# ---------------------------------------------------------------
# PAIR term model and fitting (common structure across all elements)
# ---------------------------------------------------------------
def pair_model(r, A, coeffs, n_pows, c_exp, k_exp):
    """Evaluate A*exp(sum_i coeffs[i]/r**n_pows[i] - c_exp*exp(k_exp*r))"""
    inner = np.zeros_like(r)
    for ci, ni in zip(coeffs, n_pows):
        inner += ci / r**ni
    inner -= c_exp * np.exp(k_exp*r)
    return A * np.exp(inner)

def fit_pair_common_structure(all_data, n_pows, target_rmse=0.001, 
                               n_restarts=1, method='lm', ftol=1e-8, xtol=1e-8,
                               A_bounds=(1e-6, 100.0), k_exp_bounds=(1e-6, 8.0), c_exp_bounds=(1e-6, 8.0)):
    """Fit all elements with common power structure.
    
    Parameters:
    -----------
    n_restarts : int
        Number of random restarts to try (helps escape local minima)
    method : str
        Optimization method: 'lm', 'trf', or 'dogbox'
    ftol, xtol : float
        Tolerance for function and parameter convergence
    A_bounds, k_exp_bounds, c_exp_bounds : tuple
        Bounds for A, k_exp, c_exp parameters
    """
    results = {}
    max_rmse = 0.0
    
    for elem, data in all_data.items():
        r = data['r']
        y_target = data['y_pair']
        
        def residual(x):
            A = x[0]
            coeffs = x[1:1+len(n_pows)]
            c_exp, k_exp = x[-2:]
            return pair_model(r, A, coeffs, n_pows, c_exp, k_exp) - y_target
        
        best_rmse = float('inf')
        best_params = None
        best_y_pred = None
        
        for restart in range(n_restarts):
            if restart == 0:
                # First try: default initial guess
                x0 = [0.5] + [0.01]*len(n_pows) + [0.5, 1.55]
            else:
                np.random.seed(restart)
                x0 = [
                    np.random.uniform(A_bounds[0], A_bounds[1]),
                ] + [np.random.uniform(-1.0, 1.0) for _ in n_pows] + [
                    np.random.uniform(c_exp_bounds[0], c_exp_bounds[1]),
                    np.random.uniform(k_exp_bounds[0], k_exp_bounds[1])
                ]
            
            lower = [A_bounds[0]] + [-np.inf]*len(n_pows) + [c_exp_bounds[0], k_exp_bounds[0]]
            upper = [A_bounds[1]] + [np.inf]*len(n_pows) + [c_exp_bounds[1], k_exp_bounds[1]]
            
            try:
                res = least_squares(residual, x0, bounds=(lower, upper), 
                                  method=method, ftol=ftol, xtol=xtol, max_nfev=50000)
                y_pred = pair_model(r, res.x[0], res.x[1:1+len(n_pows)], n_pows, res.x[-2], res.x[-1])
                rmse_val = rmse(y_target, y_pred)
                
                if rmse_val < best_rmse:
                    best_rmse = rmse_val
                    best_params = res.x
                    best_y_pred = y_pred
            except:
                continue
        
        if best_params is None:
            # Fallback to default
            x0 = [0.5] + [0.01]*len(n_pows) + [0.5, 1.55]
            lower = [A_bounds[0]] + [-np.inf]*len(n_pows) + [c_exp_bounds[0], k_exp_bounds[0]]
            upper = [A_bounds[1]] + [np.inf]*len(n_pows) + [c_exp_bounds[1], k_exp_bounds[1]]
            res = least_squares(residual, x0, bounds=(lower, upper), max_nfev=50000)
            best_params = res.x
            best_y_pred = pair_model(r, best_params[0], best_params[1:1+len(n_pows)], n_pows, best_params[-2], best_params[-1])
            best_rmse = rmse(y_target, best_y_pred)
        
        mae_val = mae(y_target, best_y_pred)
        
        results[elem] = {
            'params': best_params,
            'rmse': best_rmse,
            'mae': mae_val,
            'y_pred': best_y_pred
        }
        max_rmse = max(max_rmse, best_rmse)
    
    return results, max_rmse


# ---------------------------------------------------------------
# DENSITY term model and fitting (common structure)
# ---------------------------------------------------------------
def dens_model(r, coeffs, n_pows, c_exp, k_exp):
    """Linear sum of power terms plus exponential decay"""
    out = np.zeros_like(r)
    for ci, ni in zip(coeffs, n_pows):
        out += ci / r**ni
    out += c_exp*np.exp(-k_exp*r)
    return out

def fit_dens_common_structure(all_data, n_pows, target_rmse=0.001,
                               n_restarts=1, method='lm', ftol=1e-8, xtol=1e-8,
                               k_exp_bounds=(1e-6, 8.0), c_exp_bounds=(1e-6, 100.0)):
    """Fit all elements with common power structure.
    
    Parameters:
    -----------
    n_restarts : int
        Number of random restarts to try
    method : str
        Optimization method: 'lm', 'trf', or 'dogbox'
    ftol, xtol : float
        Tolerance for function and parameter convergence
    k_exp_bounds, c_exp_bounds : tuple
        Bounds for exponential parameters
    """
    results = {}
    max_rmse = 0.0
    
    for elem, data in all_data.items():
        r = data['r']
        y_target = data['y_dens']
        
        def residual(x):
            coeffs = x[:len(n_pows)]
            c_exp, k_exp = x[-2:]
            return dens_model(r, coeffs, n_pows, c_exp, k_exp) - y_target
        
        best_rmse = float('inf')
        best_params = None
        best_y_pred = None
        
        for restart in range(n_restarts):
            if restart == 0:
                x0 = [1.0]*len(n_pows) + [2.0, 1.18]
            else:
                np.random.seed(restart)
                x0 = [np.random.uniform(-10.0, 10.0) for _ in n_pows] + [
                    np.random.uniform(c_exp_bounds[0], c_exp_bounds[1]),
                    np.random.uniform(k_exp_bounds[0], k_exp_bounds[1])
                ]
            
            lower = [-np.inf]*len(n_pows) + [c_exp_bounds[0], k_exp_bounds[0]]
            upper = [np.inf]*len(n_pows) + [c_exp_bounds[1], k_exp_bounds[1]]
            
            try:
                res = least_squares(residual, x0, bounds=(lower, upper),
                                  method=method, ftol=ftol, xtol=xtol, max_nfev=10000)
                y_pred = dens_model(r, res.x[:len(n_pows)], n_pows, res.x[-2], res.x[-1])
                rmse_val = rmse(y_target, y_pred)
                
                if rmse_val < best_rmse:
                    best_rmse = rmse_val
                    best_params = res.x
                    best_y_pred = y_pred
            except:
                continue
        
        if best_params is None:
            x0 = [1.0]*len(n_pows) + [2.0, 1.18]
            lower = [-np.inf]*len(n_pows) + [c_exp_bounds[0], k_exp_bounds[0]]
            upper = [np.inf]*len(n_pows) + [c_exp_bounds[1], k_exp_bounds[1]]
            res = least_squares(residual, x0, bounds=(lower, upper), max_nfev=10000)
            best_params = res.x
            best_y_pred = dens_model(r, best_params[:len(n_pows)], n_pows, best_params[-2], best_params[-1])
            best_rmse = rmse(y_target, best_y_pred)
        
        mae_val = mae(y_target, best_y_pred)
        
        results[elem] = {
            'params': best_params,
            'rmse': best_rmse,
            'mae': mae_val,
            'y_pred': best_y_pred
        }
        max_rmse = max(max_rmse, best_rmse)
    
    return results, max_rmse


print("All functions defined. Ready to search for common master equations.")


# ---------------------------------------------------------------
# EMBED term model and fitting (common structure)
# ---------------------------------------------------------------
def embed_model(rho, coeffs, powers):
    """Embedding function: sum of rho powers"""
    out = np.zeros_like(rho)
    for ci, pi in zip(coeffs, powers):
        if pi == 0.5:
            out += ci * np.sqrt(rho)
        else:
            out += ci * rho**pi
    return out

def fit_embed_common_structure(all_data, powers, target_rmse=0.001,
                                n_restarts=1, method='lm', ftol=1e-8, xtol=1e-8):
    """Fit all elements with common power structure.
    
    Parameters:
    -----------
    n_restarts : int
        Number of random restarts to try
    method : str
        Optimization method: 'lm', 'trf', or 'dogbox'
    ftol, xtol : float
        Tolerance for function and parameter convergence
    """
    results = {}
    max_rmse = 0.0
    
    for elem, data in all_data.items():
        rho = data['rho']
        y_target = data['y_embed']
        
        # Filter out negative or zero rho
        valid = rho > 1e-10
        rho_valid = rho[valid]
        y_target_valid = y_target[valid]
        
        if len(rho_valid) == 0:
            continue
        
        def residual(x):
            return embed_model(rho_valid, x, powers) - y_target_valid
        
        best_rmse = float('inf')
        best_params = None
        best_y_pred = None
        
        for restart in range(n_restarts):
            if restart == 0:
                x0 = [-1.0] * len(powers)
            else:
                np.random.seed(restart)
                x0 = [np.random.uniform(-10.0, 10.0) for _ in powers]
            
            try:
                res = least_squares(residual, x0, method=method, ftol=ftol, xtol=xtol, max_nfev=10000)
                y_pred = embed_model(rho, res.x, powers)
                rmse_val = rmse(y_target, y_pred)
                
                if rmse_val < best_rmse:
                    best_rmse = rmse_val
                    best_params = res.x
                    best_y_pred = y_pred
            except:
                continue
        
        if best_params is None:
            x0 = [-1.0] * len(powers)
            res = least_squares(residual, x0, max_nfev=10000)
            best_params = res.x
            best_y_pred = embed_model(rho, best_params, powers)
            best_rmse = rmse(y_target, best_y_pred)
        
        mae_val = mae(y_target, best_y_pred)
        
        results[elem] = {
            'params': best_params,
            'rmse': best_rmse,
            'mae': mae_val,
            'y_pred': best_y_pred
        }
        max_rmse = max(max_rmse, best_rmse)
    
    return results, max_rmse


# ==============================================================
# OPTIMIZATION CONTROLS
# ==============================================================

# 1. USE BASIS FUNCTIONS FROM CSV
pair_candidates_extended = PAIR_BASIS
dens_candidates_extended = DENS_BASIS
embed_candidates_extended = EMBED_BASIS

# 2. OPTIMIZATION SETTINGS
OPTIMIZATION_CONFIG = {
    'n_restarts': 50,
    'method': 'trf',  # 'lm' (Levenberg-Marquardt), 'trf' (Trust Region), 'dogbox'
    'ftol': 1e-10,    # Function tolerance (lower = more precise)
    'xtol': 1e-10,    # Parameter tolerance (lower = more precise)
}

# 3. PARAMETER BOUNDS (adjust if optimizer is hitting limits)
PAIR_BOUNDS = {
    'A_bounds': (1e-8, 200.0),      # Amplitude bounds
    'c_exp_bounds': (1e-8, 10.0),   # Exponential coefficient bounds
    'k_exp_bounds': (1e-8, 10.0),   # Exponential decay bounds
}

DENS_BOUNDS = {
    'c_exp_bounds': (1e-8, 200.0),  # Exponential coefficient bounds
    'k_exp_bounds': (1e-8, 10.0),   # Exponential decay bounds
}

# 4. DATA SAMPLING (in prepare_all_data)
N_POINTS = 2000  # More points = better fit (but slower)

print("Optimization controls configured:")
print(f"  Restarts: {OPTIMIZATION_CONFIG['n_restarts']}")
print(f"  Method: {OPTIMIZATION_CONFIG['method']}")
print(f"  Tolerances: ftol={OPTIMIZATION_CONFIG['ftol']}, xtol={OPTIMIZATION_CONFIG['xtol']}")
print(f"  Data points: {N_POINTS}")


# ---------------------------------------------------------------
# Search for best common structure
# Constraints: Pair up to 3 power terms + 1 exp, Density dominant term + 1 power + exp, Embed 1-3 terms
# ---------------------------------------------------------------
TARGET_RMSE = 0.001  # 1 meV

pair_candidates = pair_candidates_extended
dens_candidates = dens_candidates_extended
embed_candidates = embed_candidates_extended

print("Searching for best common structure...")
print(f"Pair candidates: {pair_candidates} (up to 4 terms inside exponential: 3 power + 1 exp)")
print(f"Density: retaining dominant term r**{DOMINANT_DENS_TERM} + one additional power + exp term (up to 3 terms total)")
print(f"Embed candidates: {embed_candidates} (up to 3 terms)")

best_pair_pows = None
best_dens_pows = None
best_embed_pows = None
best_max_rmse = float('inf')
best_pair_results = None

# Search for pair structure (up to 4 terms total inside exponential: power terms + exp term)
print("\n" + "="*60)
print("Searching PAIR structure (up to 4 terms inside exp: power terms + exp term)...")
print("="*60)

for n_power_terms in [0, 1, 2, 3]:
    if n_power_terms == 0:
        # Only exponential term (1 term total)
        n_pows = []
        results, max_rmse = fit_pair_common_structure(
            ALL_DATA, n_pows, TARGET_RMSE,
            n_restarts=OPTIMIZATION_CONFIG['n_restarts'],
            method=OPTIMIZATION_CONFIG['method'],
            ftol=OPTIMIZATION_CONFIG['ftol'],
            xtol=OPTIMIZATION_CONFIG['xtol'],
            **PAIR_BOUNDS
        )
        if max_rmse < best_max_rmse:
            best_pair_pows = n_pows
            best_max_rmse = max_rmse
            best_pair_results = results
            print(f"  Found better: {n_pows} (0 power + 1 exp) → max RMSE = {max_rmse:.6f} eV")
        if max_rmse < TARGET_RMSE:
            print(f"  ✓ Target achieved with {n_pows}!")
            break
    else:
        improved_this_level = False
        level_best_rmse = float('inf')
        for combo in combinations(pair_candidates, n_power_terms):
            n_pows = sorted(list(combo), reverse=True)
            results, max_rmse = fit_pair_common_structure(
                ALL_DATA, n_pows, TARGET_RMSE,
                n_restarts=OPTIMIZATION_CONFIG['n_restarts'],
                method=OPTIMIZATION_CONFIG['method'],
                ftol=OPTIMIZATION_CONFIG['ftol'],
                xtol=OPTIMIZATION_CONFIG['xtol'],
                **PAIR_BOUNDS
            )
            
            if max_rmse < level_best_rmse:
                level_best_rmse = max_rmse
            
            if max_rmse < best_max_rmse:
                best_pair_pows = n_pows
                best_max_rmse = max_rmse
                best_pair_results = results
                improved_this_level = True
                print(f"  Found better: {n_pows} ({len(n_pows)} power + 1 exp = {len(n_pows)+1} total) → max RMSE = {max_rmse:.6f} eV")
                
                # Check individual element errors
                high_error_elements = [elem for elem, res in results.items() if res['rmse'] > 0.1]
                if high_error_elements:
                    print(f"    High errors (>0.1 eV): {high_error_elements}")
            
            if max_rmse < TARGET_RMSE:
                print(f"  ✓ Target achieved with {n_pows}!")
                break
        
        if level_best_rmse < TARGET_RMSE:
            break
        # If we didn't improve this level and already have 2+ terms, we can stop
        elif not improved_this_level and n_power_terms >= 2:
            # If we didn't improve with 2 terms, try 3 terms before stopping
            if n_power_terms == 2:
                continue
            else:
                break

print(f"\nBest Pair structure: {best_pair_pows} ({len(best_pair_pows)} power terms + 1 exp term = {len(best_pair_pows)+1} total)")
print(f"Max RMSE across all elements: {best_max_rmse:.6f} eV")

# Print individual element errors for diagnostics
if best_pair_results:
    print("\nIndividual element RMSE:")
    for elem in sorted(ALL_DATA.keys()):
        rmse_val = best_pair_results[elem]['rmse']
        status = "✓" if rmse_val < TARGET_RMSE else "✗"
        print(f"  {status} {elem}: {rmse_val:.6f} eV")


# Search for density structure, The dominant term is fixed, so we search: [dominant_term, additional_term] + exp term
print("\n" + "="*60)
print(f"Searching DENSITY structure (retaining dominant term r**{DOMINANT_DENS_TERM} + one additional power + exp term)...")
print("="*60)

best_dens_max_rmse = float('inf')
best_dens_pows = None
best_dens_results = None

# First try with just dominant term + exp (2 terms total)
n_pows = [DOMINANT_DENS_TERM]
results, max_rmse = fit_dens_common_structure(
    ALL_DATA, n_pows, TARGET_RMSE,
    n_restarts=OPTIMIZATION_CONFIG['n_restarts'],
    method=OPTIMIZATION_CONFIG['method'],
    ftol=OPTIMIZATION_CONFIG['ftol'],
    xtol=OPTIMIZATION_CONFIG['xtol'],
    **DENS_BOUNDS
)

if max_rmse < best_dens_max_rmse:
    best_dens_pows = n_pows
    best_dens_max_rmse = max_rmse
    best_dens_results = results
    print(f"  Found better: {n_pows} (dominant term r**{DOMINANT_DENS_TERM} + 1 exp = 2 total) → max RMSE = {max_rmse:.6f} eV")

if max_rmse < TARGET_RMSE:
    print(f"  ✓ Target achieved with {n_pows}!")
else:
    # Try adding one additional power term (3 terms total: 2 power + 1 exp)
    # Get remaining candidates (exclude dominant term)
    remaining_candidates = [p for p in dens_candidates if p != DOMINANT_DENS_TERM]
    
    for additional_term in remaining_candidates:
        n_pows = sorted([DOMINANT_DENS_TERM, additional_term], reverse=True)
        results, max_rmse = fit_dens_common_structure(
            ALL_DATA, n_pows, TARGET_RMSE,
            n_restarts=OPTIMIZATION_CONFIG['n_restarts'],
            method=OPTIMIZATION_CONFIG['method'],
            ftol=OPTIMIZATION_CONFIG['ftol'],
            xtol=OPTIMIZATION_CONFIG['xtol'],
            **DENS_BOUNDS
        )
        
        if max_rmse < best_dens_max_rmse:
            best_dens_pows = n_pows
            best_dens_max_rmse = max_rmse
            best_dens_results = results
            print(f"  Found better: {n_pows} (dominant term r**{DOMINANT_DENS_TERM} + r**{additional_term} + 1 exp = 3 total) → max RMSE = {max_rmse:.6f} eV")
        
        if max_rmse < TARGET_RMSE:
            print(f"  ✓ Target achieved with {n_pows}!")
            break

print(f"\nBest Density structure: {best_dens_pows} ({len(best_dens_pows)} power terms + 1 exp term = {len(best_dens_pows)+1} total)")
print(f"Max RMSE across all elements: {best_dens_max_rmse:.6f} eV")


# Search for embed structure (up to 3 terms)
print("\n" + "="*60)
print("Searching EMBED structure (up to 3 terms)...")
print("="*60)

best_embed_max_rmse = float('inf')
best_embed_pows = None
best_embed_results = None

for n_terms in [1, 2, 3]:
    for combo in combinations(embed_candidates, n_terms):
        powers = sorted(list(combo))
        results, max_rmse = fit_embed_common_structure(
            ALL_DATA, powers, TARGET_RMSE,
            n_restarts=OPTIMIZATION_CONFIG['n_restarts'],
            method=OPTIMIZATION_CONFIG['method'],
            ftol=OPTIMIZATION_CONFIG['ftol'],
            xtol=OPTIMIZATION_CONFIG['xtol']
        )
        
        if max_rmse < best_embed_max_rmse:
            best_embed_pows = powers
            best_embed_max_rmse = max_rmse
            best_embed_results = results
            print(f"  Found better: {powers} ({len(powers)} terms) → max RMSE = {max_rmse:.6f} eV")
        
        if max_rmse < TARGET_RMSE:
            print(f"  ✓ Target achieved with {powers}!")
            break
    
    if best_embed_max_rmse < TARGET_RMSE:
        break

print(f"\nBest Embed structure: {best_embed_pows} ({len(best_embed_pows)} terms)")
print(f"Max RMSE across all elements: {best_embed_max_rmse:.6f} eV")


# ---------------------------------------------------------------
# Display final common master equations
# ---------------------------------------------------------------
print("\n" + "="*60)
print("COMMON MASTER EQUATIONS")
print("="*60)

print(f"\nCommon Pair structure: {best_pair_pows}")
print(f"Common Density structure: {best_dens_pows}")
print(f"Common Embed structure: {best_embed_pows}")

print("\n" + "-"*60)
print("Results for each element:")
print("-"*60)

for elem in sorted(ALL_DATA.keys()):
    print(f"\n{elem}:")
    
    # Pair
    pair_res = best_pair_results[elem]
    A = pair_res['params'][0]
    coeffs = pair_res['params'][1:1+len(best_pair_pows)]
    c_exp, k_exp = pair_res['params'][-2:]
    inner = " + ".join([f"{ci:+.6f}/r**{ni}" for ci,ni in zip(coeffs, best_pair_pows)])
    print(f"  Pair(r) = {A:.6f} * exp({inner} - {c_exp:.6f}*exp({k_exp:.6f}*r))")
    print(f"    RMSE = {pair_res['rmse']:.6f} eV, MAE = {pair_res['mae']:.6f} eV")
    
    # Density
    dens_res = best_dens_results[elem]
    coeffs_d = dens_res['params'][:len(best_dens_pows)]
    c_exp_d, k_exp_d = dens_res['params'][-2:]
    inner_d = " + ".join([f"{ci:+.6f}/r**{ni}" for ci,ni in zip(coeffs_d, best_dens_pows)])
    print(f"  Density(r) = {inner_d} + {c_exp_d:.6f}*exp(-{k_exp_d:.6f}*r)")
    print(f"    RMSE = {dens_res['rmse']:.6f} eV, MAE = {dens_res['mae']:.6f} eV")
    
    # Embed
    embed_res = best_embed_results[elem]
    coeffs_e = embed_res['params']
    terms = []
    for ci, pi in zip(coeffs_e, best_embed_pows):
        if pi == 0.5:
            terms.append(f"{ci:+.6f}*sqrt(rho)")
        else:
            terms.append(f"{ci:+.6f}*rho**{pi}")
    print(f"  Embed(rho) = {' + '.join(terms)}")
    print(f"    RMSE = {embed_res['rmse']:.6f} eV, MAE = {embed_res['mae']:.6f} eV")


# ---------------------------------------------------------------
# Plot results
# ---------------------------------------------------------------
for elem in sorted(ALL_DATA.keys()):
    data = ALL_DATA[elem]
    r = data['r']
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 12))
    
    # Pair
    axes[0].plot(r, data['y_pair'], 'k-', lw=2, label='Original')
    axes[0].plot(r, best_pair_results[elem]['y_pred'], 'r--', lw=2, 
                 label=f"Master (RMSE={best_pair_results[elem]['rmse']:.6f} eV)")
    axes[0].set_ylabel('Pair')
    axes[0].set_title(f'{elem} - Pair Function')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Density
    axes[1].plot(r, data['y_dens'], 'k-', lw=2, label='Original')
    axes[1].plot(r, best_dens_results[elem]['y_pred'], 'r--', lw=2,
                 label=f"Master (RMSE={best_dens_results[elem]['rmse']:.6f} eV)")
    axes[1].set_ylabel('Density')
    axes[1].set_title(f'{elem} - Density Function')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Embed
    rho = data['rho']
    axes[2].plot(rho, data['y_embed'], 'k-', lw=2, label='Original')
    axes[2].plot(rho, best_embed_results[elem]['y_pred'], 'r--', lw=2,
                 label=f"Master (RMSE={best_embed_results[elem]['rmse']:.6f} eV)")
    axes[2].set_xlabel('Density (rho)')
    axes[2].set_ylabel('Embedding Energy')
    axes[2].set_title(f'{elem} - Embedding Function')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{elem}_FM.png', dpi=150)
    plt.show()

print("\nPlots saved!")


# ---------------------------------------------------------------
# Save master equations to .txt file
# ---------------------------------------------------------------
output_filename = 'FM_equations.txt'

with open(output_filename, 'w') as f:
    f.write("="*80 + "\n")
    f.write("COMMON MASTER EQUATIONS\n")
    f.write("="*80 + "\n\n")
    
    f.write(f"Common Pair structure: {best_pair_pows}\n")
    f.write(f"Common Density structure: {best_dens_pows}\n")
    f.write(f"Common Embed structure: {best_embed_pows}\n\n")
    
    f.write("="*80 + "\n")
    f.write("ELEMENT-SPECIFIC PARAMETERS\n")
    f.write("="*80 + "\n\n")
    
    for elem in sorted(ALL_DATA.keys()):
        f.write(f"\n{elem}:\n")
        f.write("-" * 80 + "\n")
        
        # Pair
        pair_res = best_pair_results[elem]
        A = pair_res['params'][0]
        coeffs = pair_res['params'][1:1+len(best_pair_pows)]
        c_exp, k_exp = pair_res['params'][-2:]
        inner = " + ".join([f"{ci:+.6f}/r**{ni}" for ci,ni in zip(coeffs, best_pair_pows)])
        f.write(f"Pair(r) = {A:.6f} * exp({inner} - {c_exp:.6f}*exp({k_exp:.6f}*r))\n")
        f.write(f"  RMSE = {pair_res['rmse']:.6f} eV, MAE = {pair_res['mae']:.6f} eV\n\n")
        
        # Density
        dens_res = best_dens_results[elem]
        coeffs_d = dens_res['params'][:len(best_dens_pows)]
        c_exp_d, k_exp_d = dens_res['params'][-2:]
        inner_d = " + ".join([f"{ci:+.6f}/r**{ni}" for ci,ni in zip(coeffs_d, best_dens_pows)])
        f.write(f"Density(r) = {inner_d} + {c_exp_d:.6f}*exp(-{k_exp_d:.6f}*r)\n")
        f.write(f"  RMSE = {dens_res['rmse']:.6f} eV, MAE = {dens_res['mae']:.6f} eV\n\n")
        
        # Embed
        embed_res = best_embed_results[elem]
        coeffs_e = embed_res['params']
        terms = []
        for ci, pi in zip(coeffs_e, best_embed_pows):
            if pi == 0.5:
                terms.append(f"{ci:+.6f}*sqrt(rho)")
            else:
                terms.append(f"{ci:+.6f}*rho**{pi}")
        f.write(f"Embed(rho) = {' + '.join(terms)}\n")
        f.write(f"  RMSE = {embed_res['rmse']:.6f} eV, MAE = {embed_res['mae']:.6f} eV\n\n")
    
    f.write("="*80 + "\n")
    f.write("SUMMARY STATISTICS\n")
    f.write("="*80 + "\n\n")
    
    # Calculate overall statistics
    pair_rmses = [best_pair_results[elem]['rmse'] for elem in ALL_DATA.keys()]
    dens_rmses = [best_dens_results[elem]['rmse'] for elem in ALL_DATA.keys()]
    embed_rmses = [best_embed_results[elem]['rmse'] for elem in ALL_DATA.keys()]
    
    f.write(f"Pair function:\n")
    f.write(f"  Max RMSE: {max(pair_rmses):.6f} eV\n")
    f.write(f"  Mean RMSE: {np.mean(pair_rmses):.6f} eV\n")
    f.write(f"  Min RMSE: {min(pair_rmses):.6f} eV\n\n")
    
    f.write(f"Density function:\n")
    f.write(f"  Max RMSE: {max(dens_rmses):.6f} eV\n")
    f.write(f"  Mean RMSE: {np.mean(dens_rmses):.6f} eV\n")
    f.write(f"  Min RMSE: {min(dens_rmses):.6f} eV\n\n")
    
    f.write(f"Embed function:\n")
    f.write(f"  Max RMSE: {max(embed_rmses):.6f} eV\n")
    f.write(f"  Mean RMSE: {np.mean(embed_rmses):.6f} eV\n")
    f.write(f"  Min RMSE: {min(embed_rmses):.6f} eV\n\n")
    
    f.write("="*80 + "\n")
    f.write(f"Generated from: {output_filename}\n")
    f.write(f"Basis functions extracted from CSV\n")
    f.write(f"Pair basis: {PAIR_BASIS}\n")
    f.write(f"Density basis: {DENS_BASIS}\n")
    f.write(f"Embed basis: {EMBED_BASIS}\n")
    f.write("="*80 + "\n")

print(f"Master equations saved to {output_filename}")
