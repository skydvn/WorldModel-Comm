"""
CR-NOMA Environment
Cognitive Radio inspired Non-Orthogonal Multiple Access system simulation
"""

import numpy as np


class CRNOMAEnvironment:
    """
    CR-NOMA Environment for two-user case

    The environment models a downlink CR-NOMA system where:
    - Base station transmits to two users (near and far)
    - Power allocation is the action
    - Channel gains and interference affect the reward
    """

    def __init__(
            self,
            num_users=2,
            path_loss_exponent=3,
            noise_power=-114,  # dBm
            max_power=23,  # dBm (200mW)
            min_rate_requirement=1.0,  # bits/s/Hz
            distance_near=10,  # meters
            distance_far=50,  # meters
            energy_weight=1.0,
            use_fading=False,
            seed=None
    ):
        """
        Initialize CR-NOMA environment

        Args:
            num_users: Number of users (default: 2)
            path_loss_exponent: Path loss exponent (default: 3)
            noise_power: Noise power in dBm (default: -114)
            max_power: Maximum transmit power in dBm (default: 23)
            min_rate_requirement: Minimum rate requirement in bits/s/Hz
            distance_near: Distance of near user in meters
            distance_far: Distance of far user in meters
            energy_weight: Weight for energy consumption in reward
            use_fading: Whether to use fading channels
            seed: Random seed
        """
        self.num_users = num_users
        self.path_loss_exponent = path_loss_exponent
        self.noise_power_dbm = noise_power
        self.max_power_dbm = max_power
        self.min_rate = min_rate_requirement
        self.distance_near = distance_near
        self.distance_far = distance_far
        self.energy_weight = energy_weight
        self.use_fading = use_fading

        if seed is not None:
            np.random.seed(seed)

        # Convert to linear scale
        self.noise_power = self._dbm_to_linear(self.noise_power_dbm)
        self.max_power = self._dbm_to_linear(self.max_power_dbm)

        # State dimension: channel gains for each user
        self.state_dim = num_users

        # Action dimension: power allocation coefficients (sum to 1)
        # For 2 users: alpha1 determines allocation, alpha2 = 1 - alpha1
        self.action_dim = num_users - 1

        # Initialize state
        self.state = None
        self.reset()

    def _dbm_to_linear(self, dbm):
        """Convert dBm to linear scale (Watts)"""
        return 10 ** ((dbm - 30) / 10)

    def _linear_to_dbm(self, linear):
        """Convert linear scale (Watts) to dBm"""
        return 10 * np.log10(linear) + 30

    def _generate_channel_gains(self):
        """Generate channel gains based on distance and fading"""
        # Path loss
        path_loss_near = (self.distance_near) ** (-self.path_loss_exponent)
        path_loss_far = (self.distance_far) ** (-self.path_loss_exponent)

        if self.use_fading:
            # Rayleigh fading (exponential distribution for power)
            fading_near = np.random.exponential(1.0)
            fading_far = np.random.exponential(1.0)
        else:
            fading_near = 1.0
            fading_far = 1.0

        h1 = path_loss_near * fading_near  # Near user
        h2 = path_loss_far * fading_far  # Far user

        return np.array([h1, h2])

    def reset(self):
        """Reset environment and return initial state"""
        self.state = self._generate_channel_gains()
        return self.state

    def step(self, action):
        """
        Execute action and return next state, reward, done

        Args:
            action: Power allocation coefficient(s)

        Returns:
            next_state: New channel state
            reward: Reward signal
            done: Episode termination flag
            info: Additional information
        """
        # Ensure action is in valid range [0, 1]
        action = np.clip(action, 0, 1)

        # For 2-user case
        if self.num_users == 2:
            alpha1 = action[0]
            alpha2 = 1 - alpha1
            alphas = np.array([alpha1, alpha2])
        else:
            # Normalize to ensure sum = 1
            alphas = action / np.sum(action)

        # Get current channel gains
        h1, h2 = self.state

        # Calculate received power for each user
        P_total = self.max_power
        P1 = alphas[0] * P_total  # Power for user 1 (near)
        P2 = alphas[1] * P_total  # Power for user 2 (far)

        # NOMA decoding:
        # User 1 (near) decodes its signal treating user 2's signal as interference
        # User 2 (far) first decodes user 1's signal, then its own

        # Signal-to-Interference-plus-Noise Ratio (SINR)
        # User 2 decodes user 1's signal first (SIC)
        SINR_2_to_1 = (h2 * P1) / (h2 * P2 + self.noise_power)

        # User 2 decodes its own signal after removing user 1's signal
        SINR_2 = (h2 * P2) / self.noise_power

        # User 1 decodes its signal treating user 2 as interference
        SINR_1 = (h1 * P1) / (h1 * P2 + self.noise_power)

        # Calculate achievable rates (bits/s/Hz)
        R1 = np.log2(1 + SINR_1)
        R2 = np.log2(1 + SINR_2)

        # SIC constraint: User 2 must successfully decode user 1's signal
        R2_to_1 = np.log2(1 + SINR_2_to_1)

        # Total sum rate
        sum_rate = R1 + R2

        # Check QoS constraints
        qos_satisfied = (R1 >= self.min_rate and
                         R2 >= self.min_rate and
                         R2_to_1 >= self.min_rate)

        # Calculate reward
        if qos_satisfied:
            # Reward = sum rate - energy consumption penalty
            energy_consumption = P_total
            reward = sum_rate - self.energy_weight * (energy_consumption / self.max_power)
        else:
            # Penalty for not meeting QoS requirements
            reward = -10.0

        # Generate next state (new channel realization)
        next_state = self._generate_channel_gains()
        self.state = next_state

        # Episode is never done (continuous task)
        done = False

        # Additional info
        info = {
            'R1': R1,
            'R2': R2,
            'R2_to_1': R2_to_1,
            'sum_rate': sum_rate,
            'qos_satisfied': qos_satisfied,
            'power_allocation': alphas,
            'SINR_1': SINR_1,
            'SINR_2': SINR_2
        }

        return next_state, reward, done, info

    def get_optimal_power_allocation(self):
        """
        Calculate optimal power allocation for current state (for benchmarking)
        This is a simple heuristic - actual optimal requires solving optimization problem
        """
        h1, h2 = self.state

        # NOMA requires more power to far user typically
        # Simple heuristic: allocate based on inverse channel gain
        weight1 = 1 / h1
        weight2 = 1 / h2

        alpha2 = weight2 / (weight1 + weight2)
        alpha1 = 1 - alpha2

        return np.array([alpha1])


class CRNOMAEnvironmentFading(CRNOMAEnvironment):
    """CR-NOMA Environment with Rayleigh fading channels"""

    def __init__(self, **kwargs):
        kwargs['use_fading'] = True
        super().__init__(**kwargs)


class CRNOMAEnvironmentMultiUser(CRNOMAEnvironment):
    """CR-NOMA Environment with K users"""

    def __init__(self, num_users=4, distances=None, **kwargs):
        """
        Initialize multi-user CR-NOMA environment

        Args:
            num_users: Number of users
            distances: List of distances for each user (if None, linearly spaced)
        """
        if distances is None:
            # Linearly space users from 10m to 100m
            distances = np.linspace(10, 100, num_users)

        self.distances = distances
        kwargs['num_users'] = num_users
        super().__init__(**kwargs)

    def _generate_channel_gains(self):
        """Generate channel gains for K users"""
        channel_gains = np.zeros(self.num_users)

        for i in range(self.num_users):
            path_loss = (self.distances[i]) ** (-self.path_loss_exponent)

            if self.use_fading:
                fading = np.random.exponential(1.0)
            else:
                fading = 1.0

            channel_gains[i] = path_loss * fading

        return channel_gains