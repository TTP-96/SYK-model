import numpy as np
import matplotlib
matplotlib.use("TkAgg")   
import matplotlib.pyplot as plt
from itertools import combinations
import argparse

"""
This script generates the SYK Hamiltonian for a given even number of Majorana fermions N,
constructs the fermion parity operator, projects the Hamiltonian into even and odd parity sectors,
and analyzes the level spacing statistics of the eigenvalues in each sector.

How to run:
python syk.py --N 10 --J 1.0 --samples 200
"""

def kron_list(mats):
    out = np.array([[1]], dtype=complex)
    for m in mats:
        out = np.kron(out, m)
    return out

def generate_gamma(N):
    """
    Generate N gamma matrices for N Majorana fermions (N even).
    The gamma matrices are constructed via chains of operators akin to a Jordan-Wigner transformation.
     gamma_{2i}   = I^(⊗i) ⊗ σ_x ⊗ σ_z^(⊗(n-i-1))
    gamma_{2i+1} = I^(⊗i) ⊗ σ_y ⊗ σ_z^(⊗(n-i-1))
    This ensures the correct anticommutation relations {gamma_a, gamma_b} = 2 delta_ab as the
    only nontrivial commutation comes from the same site and {sigma_x, sigma_y} = 0
    """

    if N % 2 != 0:
        raise ValueError("N must be even.")
    n = N // 2
    print(f"Generating {N} gamma matrices for {n} fermions.")

    sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
    sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)

    gamma = []
    for i in range(n):
        mats = []
        # First gamma matrix (sigma_x at i, sigma_z after, I2 before)
        for j in range(n):
            if j < i:
                mats.append(I2)
            elif j == i:
                mats.append(sigma_x)
            else:
                mats.append(sigma_z)
        gamma.append(kron_list(mats))

        mats = []
        # Second: gamma matrix (sigma_y at i, sigma_z after, I2 before)
        for j in range(n):
            if j < i:
                mats.append(I2)
            elif j == i:
                mats.append(sigma_y)
            else:
                mats.append(sigma_z)
        gamma.append(kron_list(mats))
    return gamma

def generate_hamiltonian(gamma, J=1.0, rng=None):
    """
    Generate the SYK Hamiltonian for N Majorana fermions using the provided gamma matrices.
    H = sum_{i<j<k<l} J_{ijkl} gamma_i gamma_j gamma_k gamma_l
    where J_{ijkl} are Gaussian random couplings with zero mean and variance ~ J^2 * 6 / N^3
    """
    
    if rng is None:
        rng = np.random.default_rng()
        
    N = len(gamma)
    dim = gamma[0].shape[0]
    
    scale = np.sqrt(6) / (N**1.5) * J
    H = np.zeros((dim, dim), dtype=complex)

    
    for i, j, k, l in combinations(range(N), 4):
        
        coupling = rng.normal(loc=0.0, scale=scale)
        H += coupling * (gamma[i] @ gamma[j] @ gamma[k] @ gamma[l])
    H = 0.5 * (H + H.conj().T)
    return H

def fermion_parity_operator(gamma):
    """
    Construct the fermion parity operator P = i^n * product_{m=0}^{n-1} gamma_{2m} gamma_{2m+1}
    where n = N/2 is the number of fermions.
    P has eigenvalues +1 (even parity) and -1 (odd parity).
    To arrive at the above expression for P, note that in general
    P=(-1)^{N_f} where N_f = sum_i c_i^dagger c_i is the fermion number operator.
    Now (-1)^{N_f} = 1 - 2 N_f = 1 - sum_i (c_i^dagger c_i + c_i c_i^dagger).
    Using c_i = (gamma_{2i} + i gamma_{2i+1})/2, we find
    c_i^dagger c_i + c_i c_i^dagger = 1 + i gamma_{2i} gamma_{2i+1}
    so that P = product_i (-i gamma_{2i} gamma_{2i+1}) = i^n * product_i gamma_{2i} gamma_{2i+1}
    """
    
    n = len(gamma) // 2
    
    P = np.eye(gamma[0].shape[0], dtype=complex)
    for m in range(n):
        P = P @ (1j * gamma[2*m] @ gamma[2*m + 1])
    P = 0.5 * (P + P.conj().T)
    return P

def project_block(H, P, parity=+1, atol=1e-8):
    """
    Project the Hamiltonian H into the parity sector defined by the fermion parity operator P.
    parity = +1 for even sector, -1 for odd sector.
    Returns the projected Hamiltonian block.
    """
    
    vals, vecs = np.linalg.eigh(P)
    
    sel = np.where(np.isclose(vals, parity, atol=atol))[0] # indices of eigenvalues close to +1 or -1
    V = vecs[:, sel] # columns of eigenvectors corresponding to selected eigenvalues
    H_block = V.conj().T @ H @ V 
    H_block = 0.5 * (H_block + H_block.conj().T)
    return H_block


# Unfolding & statistics

def local_unfold(e_sorted, w=2):
    e = np.asarray(e_sorted, float)
    if len(e) < 2*w+3:  # too few levels
        return np.array([])
    s = np.diff(e)
    # local mean spacing using neighborhood of width w on each side
    denom = e[2*w+1:] - e[:-2*w-1]      
    s_loc_mean = denom / (2*w+1)
    s_unf = s[w:-w] / s_loc_mean
    return s_unf / s_unf.mean()


def unfold_eigs(eigs_sorted, clip=1, poly_deg=None):
    """
    Unfold the sorted eigenvalues `eigs_sorted` by fitting a polynomial
    of degree `poly_deg` to the integrated density of states, excluding
    `clip` eigenvalues from each edge of the spectrum.
    Returns the unfolded level spacings.
    """
    
    e = np.asarray(eigs_sorted, dtype=float)

    
    if len(e) < 5:
        return np.array([])
    
    if 2*clip >= len(e)-2: # too few levels
        clip = max(0, len(e)//4)
        
    e_bulk = e[clip:len(e)-clip] # energies excluding edges
    staircase = np.arange(1, len(e_bulk)+1) # staircase of energies
    
    if poly_deg is None:
        poly_deg = min(3, max(3, len(e_bulk)//6)) # heuristic choice of polynomial degree
        
    p = np.polyfit(e_bulk, staircase, deg=poly_deg) # polynomial fit to staircase
    
    N_of_E = np.poly1d(p) # integrated density of states
    rho = np.polyder(N_of_E) # density of states
    delta_e = np.diff(e_bulk) # folded spacings
    s_unf = rho(e_bulk[:-1]) * delta_e # unfolded spacings
    
    # print folded and unfolded spacings
    # print(f"folded spacings: {delta_e}")
    # print(f"unfolded spacings: {s_unf}")
    

    if np.mean(s_unf) > 0:
        s_unf /= np.mean(s_unf)


    # Plot N_of_E, rho, staircase, and unfolded spacings for debugging
    if False:
        import matplotlib.pyplot as plt
        xs = np.linspace(-3, 3, 400)
        plt.figure(figsize=(12, 8))
        plt.subplot(2, 2, 1)
        plt.plot(e, np.arange(1, len(e)+1), 'b.', label="staircase")
        plt.plot(xs, N_of_E(xs), 'r-', label=f"fit deg={poly_deg}")
        plt.xlabel("E")
        plt.ylabel("N(E)")
        plt.legend()
        plt.title("Integrated Density of States")
        plt.subplot(2, 2, 2)
        plt.plot(xs, rho(xs), 'r-', label="rho(E)")
        plt.xlabel("E")
        plt.ylabel("rho(E)")
        plt.legend()
        plt.title("Density of States")
        plt.subplot(2, 2, 3)
        plt.plot(e_bulk[:-1], s_unf, 'g.')
        plt.xlabel("E")
        plt.ylabel("Unfolded spacing s")
        plt.title("Unfolded Level Spacings")
        
        plt.subplot(2, 2, 4)
        plt.hist(s_unf, bins=30, density=True, alpha=0.6)
        plt.xlabel("Unfolded spacing s")
        plt.ylabel("P(s)")
        plt.title("Histogram of Unfolded Spacings")
        plt.tight_layout()


        # plot also folded spacings and histogram 
        plt.figure(figsize=(6,4))
        plt.subplot(1, 2, 1)
        plt.hist(delta_e, bins=30, density=True, alpha=0.6)
        plt.xlabel("Folded spacing")
        plt.ylabel("P(ΔE)")
        plt.title("Histogram of Folded Spacings")
        plt.subplot(1, 2, 2)
        
        plt.plot(e_bulk[:-1], delta_e, 'k.', alpha=0.3, label="folded spacing")
        plt.legend()
        plt.xlabel("E")
        plt.ylabel("Folded spacing")
        plt.title("Folded Level Spacings")
        plt.tight_layout()
        

        plt.show()
        
        
    # exit()
        
    return s_unf

def wigner_surmise(x, beta):
    if beta == 1: # GOE
        return 0.5*np.pi * x * np.exp(-0.25*np.pi*x**2)
    elif beta == 2: # GUE
        return (32/(np.pi**2)) * (x**2) * np.exp(-4*x**2/np.pi)
    elif beta == 4: # GSE
        coeff = (2**18) / (3**6 * np.pi**3)
        return coeff * (x**4) * np.exp(-64*x**2/(9*np.pi))
    else:
        raise ValueError("beta must be 1, 2, or 4.")

def ensemble_for_N_mod8(N):
    m = N % 8
    if m == 0:
        return "GOE", 1
    elif m in (2, 6):
        return "GUE", 2
    elif m == 4:
        return "GSE", 4
    else:
        return "GUE", 2



def remove_kramers_pairs(eigs, tol=1e-10):
    e = np.sort(np.real_if_close(eigs))
    keep = []
    i = 0
    while i < len(e):
        keep.append(e[i])
        if i+1 < len(e) and abs(e[i+1] - e[i]) < tol:
            i += 2
        else:
            i += 1
    return np.array(keep)    

def main():

    # CLI args
    parser = argparse.ArgumentParser(description="SYK model level spacing statistics")
    parser.add_argument("--N", type=int, default=10, help="Number of Majorana fermions (even)")
    parser.add_argument("--J", type=float, default=1.0, help="Coupling strength J")
    parser.add_argument("--samples", type=int, default=200, help="Number of Hamiltonian realizations to sample")
    args = parser.parse_args()
    N = args.N
    J = args.J
    n_samples = args.samples
    
    
    rng = np.random.default_rng(40)

    gamma = generate_gamma(N)
    P = fermion_parity_operator(gamma)      
    ens_name, beta = ensemble_for_N_mod8(N)

    s_even_all = []
    s_odd_all = []
    s_all = []

    for _ in range(n_samples):
        H = generate_hamiltonian(gamma, J=J, rng=rng)
        #s = unfold_eigs(np.sort(np.real_if_close(np.linalg.eigvalsh(H))), clip=1)
        # if s.size > 0:
        #     s_all.extend(s)
        H_even = project_block(H, P, parity=+1)
        H_odd  = project_block(H, P, parity=-1)

        e_even = np.sort(np.real_if_close(np.linalg.eigvalsh(H_even)))
        e_odd  = np.sort(np.real_if_close(np.linalg.eigvalsh(H_odd)))
        # print(f"e_even = {e_even}")
        # print(f"e_odd  = {e_odd}")

        
        if N % 8 == 4:
            e_even = remove_kramers_pairs(e_even)
            e_odd  = remove_kramers_pairs(e_odd)
        

        # s_even = unfold_eigs(e_even, clip=1)
        # s_odd  = unfold_eigs(e_odd,  clip=1)
        s_even = local_unfold(e_even, w=2)
        s_odd  = local_unfold(e_odd,  w=2)
        # print(f"s_even = {s_even}")
        # print(f"s_odd  = {s_odd}")
        
        
        if s_even.size > 0:
            s_even_all.extend(s_even)
        if s_odd.size > 0:
            s_odd_all.extend(s_odd)
    s_all = s_even_all + s_odd_all

    # Plot combined histograms
    xs = np.linspace(0, 3, 400)
    plt.figure(figsize=(7, 5))
    plt.hist(s_all, bins=100, density=True, alpha=0.6, label="SYK (pooled)")
    plt.plot(xs, wigner_surmise(xs, beta), 'r-', lw=2, label=f"{ens_name} surmise")
    plt.xlabel("Unfolded spacing s")
    plt.ylabel("P(s)")
    plt.title(f"SYK N={N} q=4 - Level Spacings (pooled over {n_samples} samples)")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
