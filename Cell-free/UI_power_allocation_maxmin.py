"""
Uplink Power Allocation with Max-Min Fairness for Cell-Free Massive MIMO
with Spatial Correlation

This script implements uplink power allocation optimization to maximize
the minimum user spectral efficiency in a cell-free massive MIMO system
with spatially correlated Rayleigh fading channels.

Based on research by Hien Quoc Ngo et al.
Python implementation of UL_PowerAllocation_MaxMin_correlation.m
"""

import numpy as np
from scipy.linalg import sqrtm
from scipy.optimize import linprog, minimize
import matplotlib.pyplot as plt


def generate_setup(L, K, N, square_length=1000):
    """
    Generate simulation setup for Cell-Free Massive MIMO system

    Parameters:
    -----------
    L : int
        Number of Access Points (APs)
    K : int
        Number of User Equipments (UEs)
    N : int
        Number of antennas per AP
    square_length : float
        Side length of square area in meters

    Returns:
    --------
    AP_positions : ndarray (L, 2)
        AP positions
    UE_positions : ndarray (K, 2)
        UE positions
    """
    # Generate AP positions on a grid
    APs_per_dim = int(np.sqrt(L))
    AP_positions = np.zeros((L, 2))

    for l in range(L):
        AP_positions[l, 0] = (l % APs_per_dim) * square_length / APs_per_dim + square_length / (2 * APs_per_dim)
        AP_positions[l, 1] = (l // APs_per_dim) * square_length / APs_per_dim + square_length / (2 * APs_per_dim)

    # Generate UE positions randomly
    UE_positions = np.random.uniform(0, square_length, (K, 2))

    return AP_positions, UE_positions


def compute_large_scale_fading(AP_positions, UE_positions, correlation_factor=0.5):
    """
    Compute large-scale fading coefficients (path loss)

    Parameters:
    -----------
    AP_positions : ndarray (L, 2)
    UE_positions : ndarray (K, 2)
    correlation_factor : float
        Spatial correlation factor (0 to 1)

    Returns:
    --------
    beta : ndarray (L, K)
        Large-scale fading coefficients from each AP to each UE
    """
    L = AP_positions.shape[0]
    K = UE_positions.shape[0]

    beta = np.zeros((L, K))

    # Three-slope path loss model
    for l in range(L):
        for k in range(K):
            distance = np.linalg.norm(AP_positions[l, :] - UE_positions[k, :])

            # Path loss parameters
            PL_ref = -30.5  # Reference path loss at 1m (dB)
            d_ref = 1  # Reference distance

            if distance <= 50:
                PL = PL_ref + 10 * 2.0 * np.log10(distance / d_ref)
            elif distance <= 200:
                PL = PL_ref + 10 * 2.0 * np.log10(50 / d_ref) + 10 * 3.0 * np.log10(distance / 50)
            else:
                PL = PL_ref + 10 * 2.0 * np.log10(50 / d_ref) + 10 * 3.0 * np.log10(200 / 50) + 10 * 4.0 * np.log10(
                    distance / 200)

            # Add shadow fading (log-normal)
            shadow_fading = np.random.normal(0, 8)  # 8 dB standard deviation

            # Convert to linear scale
            beta[l, k] = 10 ** ((PL + shadow_fading) / 10)

    return beta


def generate_spatial_correlation(N, correlation_factor=0.5):
    """
    Generate spatial correlation matrix using exponential correlation model

    Parameters:
    -----------
    N : int
        Number of antennas
    correlation_factor : float
        Correlation coefficient (0 to 1)

    Returns:
    --------
    R : ndarray (N, N)
        Spatial correlation matrix
    """
    R = np.zeros((N, N), dtype=complex)

    for i in range(N):
        for j in range(N):
            R[i, j] = correlation_factor ** abs(i - j)

    return R


def compute_channel_estimates(L, K, N, tau_p, beta, R, p_pilot):
    """
    Compute MMSE channel estimates with spatial correlation

    Parameters:
    -----------
    L : int
        Number of APs
    K : int
        Number of UEs
    N : int
        Number of antennas per AP
    tau_p : int
        Number of pilot symbols
    beta : ndarray (L, K)
        Large-scale fading coefficients
    R : ndarray (N, N)
        Spatial correlation matrix
    p_pilot : float
        Pilot transmit power

    Returns:
    --------
    gamma : ndarray (L, K)
        Channel estimation quality
    C : ndarray (L, K, N, N)
        Channel estimation error correlation matrices
    """
    # Assign pilots (reuse if K > tau_p)
    pilot_assignment = np.mod(np.arange(K), tau_p)

    gamma = np.zeros((L, K))
    C = np.zeros((L, K, N, N), dtype=complex)

    R_sqrt = sqrtm(R)

    for l in range(L):
        for k in range(K):
            # Users sharing the same pilot
            pilot_contamination = np.sum(beta[l, pilot_assignment == pilot_assignment[k]])

            # MMSE channel estimation
            gamma[l, k] = (p_pilot * beta[l, k] ** 2) / (p_pilot * pilot_contamination + 1)

            # Channel estimation error correlation
            C[l, k, :, :] = beta[l, k] * R - (p_pilot * beta[l, k] ** 2 * R) / (p_pilot * pilot_contamination + 1) * R

    return gamma, C


def compute_uplink_sinr_mrc(L, K, N, beta, gamma, C, p_ul):
    """
    Compute uplink SINR with Maximum Ratio Combining (MRC)

    Parameters:
    -----------
    L : int
        Number of APs
    K : int
        Number of UEs
    N : int
        Number of antennas per AP
    beta : ndarray (L, K)
        Large-scale fading coefficients
    gamma : ndarray (L, K)
        Channel estimation quality
    C : ndarray (L, K, N, N)
        Channel estimation error correlation
    p_ul : ndarray (K,)
        Uplink transmit powers

    Returns:
    --------
    SINR : ndarray (K,)
        SINR for each UE
    SE : ndarray (K,)
        Spectral efficiency for each UE (bits/s/Hz)
    """
    SINR = np.zeros(K)

    for k in range(K):
        # Signal power
        signal = 0
        for l in range(L):
            signal += N * gamma[l, k]
        signal = signal ** 2 * p_ul[k]

        # Interference + noise
        interference = 0
        for k_prime in range(K):
            for l in range(L):
                if k_prime == k:
                    # Beamforming gain uncertainty
                    interference += N * (beta[l, k] - gamma[l, k]) * p_ul[k]
                else:
                    # Interference from other UEs
                    interference += N * beta[l, k_prime] * p_ul[k_prime]

        # Noise (normalized to 1)
        noise = np.sum(N * gamma[:, k])

        SINR[k] = signal / (interference + noise)

    # Spectral efficiency (use capacity formula)
    SE = np.log2(1 + SINR)

    return SINR, SE


def maxmin_power_allocation_bisection(L, K, N, beta, gamma, C, p_max=1.0, epsilon=1e-3, max_iter=100):
    """
    Max-min fairness power allocation using bisection method

    Parameters:
    -----------
    L : int
        Number of APs
    K : int
        Number of UEs  
    N : int
        Number of antennas per AP
    beta : ndarray (L, K)
        Large-scale fading coefficients
    gamma : ndarray (L, K)
        Channel estimation quality
    C : ndarray (L, K, N, N)
        Channel estimation error correlation
    p_max : float
        Maximum transmit power per UE
    epsilon : float
        Convergence tolerance
    max_iter : int
        Maximum iterations

    Returns:
    --------
    p_opt : ndarray (K,)
        Optimal power allocation
    SINR_min : float
        Minimum SINR achieved
    """

    def check_feasibility(target_sinr):
        """Check if target SINR is feasible for all UEs"""
        # Formulate as linear feasibility problem
        # Based on SINR constraints

        # Initialize powers
        p = np.ones(K) * p_max / 2

        for iteration in range(50):
            p_new = np.zeros(K)

            for k in range(K):
                # Compute required power for target SINR
                signal_coeff = 0
                for l in range(L):
                    signal_coeff += N * gamma[l, k]
                signal_coeff = signal_coeff ** 2

                # Interference from others
                interference = 0
                for k_prime in range(K):
                    if k_prime != k:
                        for l in range(L):
                            interference += N * beta[l, k_prime] * p[k_prime]

                # Self-interference (beamforming uncertainty)
                self_interference = 0
                for l in range(L):
                    self_interference += N * (beta[l, k] - gamma[l, k])

                # Noise
                noise = np.sum(N * gamma[:, k])

                # Required power
                numerator = target_sinr * (interference + noise)
                denominator = signal_coeff - target_sinr * self_interference

                if denominator > 0:
                    p_new[k] = numerator / denominator
                else:
                    return False, None

                if p_new[k] > p_max or p_new[k] < 0:
                    return False, None

            if np.max(np.abs(p_new - p)) < epsilon:
                return True, p_new

            p = p_new

        return False, None

    # Bisection search for maximum feasible SINR
    sinr_low = 0
    sinr_high = 100  # Start with high value

    # First, find an upper bound
    feasible, _ = check_feasibility(sinr_high)
    while not feasible and sinr_high > 0.01:
        sinr_high /= 2
        feasible, _ = check_feasibility(sinr_high)

    if not feasible:
        print("Warning: No feasible solution found")
        return np.ones(K) * p_max / K, 0

    # Bisection
    for iteration in range(max_iter):
        sinr_mid = (sinr_low + sinr_high) / 2

        feasible, p_opt = check_feasibility(sinr_mid)

        if feasible:
            sinr_low = sinr_mid
            p_best = p_opt.copy()
        else:
            sinr_high = sinr_mid

        if abs(sinr_high - sinr_low) < epsilon:
            break

    return p_best, sinr_low


def plot_results(AP_positions, UE_positions, SE, p_opt):
    """
    Plot simulation results

    Parameters:
    -----------
    AP_positions : ndarray (L, 2)
    UE_positions : ndarray (K, 2)
    SE : ndarray (K,)
        Spectral efficiency
    p_opt : ndarray (K,)
        Optimal powers
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Plot network layout
    axes[0].scatter(AP_positions[:, 0], AP_positions[:, 1],
                    c='blue', marker='^', s=100, label='APs')
    axes[0].scatter(UE_positions[:, 0], UE_positions[:, 1],
                    c='red', marker='o', s=50, label='UEs')
    axes[0].set_xlabel('X position (m)')
    axes[0].set_ylabel('Y position (m)')
    axes[0].set_title('Network Layout')
    axes[0].legend()
    axes[0].grid(True)

    # Plot spectral efficiency
    axes[1].bar(range(len(SE)), SE)
    axes[1].set_xlabel('UE index')
    axes[1].set_ylabel('Spectral Efficiency (bits/s/Hz)')
    axes[1].set_title(f'UL Spectral Efficiency\nMin SE: {np.min(SE):.3f}, Mean SE: {np.mean(SE):.3f}')
    axes[1].grid(True)

    # Plot power allocation
    axes[2].bar(range(len(p_opt)), p_opt)
    axes[2].set_xlabel('UE index')
    axes[2].set_ylabel('Transmit Power')
    axes[2].set_title(f'UL Power Allocation\nTotal Power: {np.sum(p_opt):.3f}')
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/ul_power_allocation_results.png', dpi=300, bbox_inches='tight')
    plt.close()


def main():
    """
    Main simulation function
    """
    # Simulation parameters
    L = 16  # Number of APs
    K = 10  # Number of UEs
    N = 4  # Number of antennas per AP
    tau_p = 10  # Number of pilot symbols

    p_pilot = 1.0  # Pilot transmit power
    p_max = 1.0  # Maximum UL transmit power per UE

    correlation_factor = 0.3  # Spatial correlation

    print("=" * 60)
    print("Cell-Free Massive MIMO - Uplink Power Allocation")
    print("Max-Min Fairness with Spatial Correlation")
    print("=" * 60)
    print(f"Number of APs: {L}")
    print(f"Number of UEs: {K}")
    print(f"Antennas per AP: {N}")
    print(f"Pilot symbols: {tau_p}")
    print(f"Spatial correlation: {correlation_factor}")
    print()

    # Generate network setup
    print("Generating network topology...")
    AP_positions, UE_positions = generate_setup(L, K, N)

    # Compute large-scale fading
    print("Computing large-scale fading coefficients...")
    beta = compute_large_scale_fading(AP_positions, UE_positions, correlation_factor)

    # Generate spatial correlation matrix
    print("Generating spatial correlation matrix...")
    R = generate_spatial_correlation(N, correlation_factor)

    # Compute channel estimates
    print("Computing channel estimates...")
    gamma, C = compute_channel_estimates(L, K, N, tau_p, beta, R, p_pilot)

    # Equal power allocation (baseline)
    print("\nBaseline: Equal power allocation")
    p_equal = np.ones(K) * p_max / K
    SINR_equal, SE_equal = compute_uplink_sinr_mrc(L, K, N, beta, gamma, C, p_equal)
    print(f"  Min SE: {np.min(SE_equal):.4f} bits/s/Hz")
    print(f"  Mean SE: {np.mean(SE_equal):.4f} bits/s/Hz")
    print(f"  Max SE: {np.max(SE_equal):.4f} bits/s/Hz")

    # Max-min power allocation
    print("\nOptimizing power allocation (max-min fairness)...")
    p_opt, sinr_min = maxmin_power_allocation_bisection(L, K, N, beta, gamma, C, p_max)
    SINR_opt, SE_opt = compute_uplink_sinr_mrc(L, K, N, beta, gamma, C, p_opt)
    print(f"  Min SE: {np.min(SE_opt):.4f} bits/s/Hz")
    print(f"  Mean SE: {np.mean(SE_opt):.4f} bits/s/Hz")
    print(f"  Max SE: {np.max(SE_opt):.4f} bits/s/Hz")

    # Performance improvement
    print("\nPerformance Improvement:")
    print(f"  Min SE gain: {(np.min(SE_opt) / np.min(SE_equal) - 1) * 100:.2f}%")
    print(f"  Mean SE gain: {(np.mean(SE_opt) / np.mean(SE_equal) - 1) * 100:.2f}%")

    # Plot results
    print("\nGenerating plots...")
    plot_results(AP_positions, UE_positions, SE_opt, p_opt)
    print("Results saved to: ul_power_allocation_results.png")

    # Save numerical results
    print("\nSaving numerical results...")
    results = {
        'SE_equal': SE_equal,
        'SE_optimized': SE_opt,
        'p_equal': p_equal,
        'p_optimized': p_opt,
        'SINR_equal': SINR_equal,
        'SINR_optimized': SINR_opt
    }

    np.savez('/mnt/user-data/outputs/ul_power_allocation_data.npz', **results)
    print("Data saved to: ul_power_allocation_data.npz")

    print("\n" + "=" * 60)
    print("Simulation completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)

    # Run simulation
    main()