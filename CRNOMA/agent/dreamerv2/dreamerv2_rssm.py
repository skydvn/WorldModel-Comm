"""
DreamerV2 World Model for CR-NOMA
Implements Recurrent State Space Model (RSSM) with discrete latents
Based on: https://github.com/danijar/dreamerv2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as dist
import numpy as np


class RSSM(nn.Module):
    """
    Recurrent State Space Model (RSSM)
    Core of DreamerV2 world model with discrete latent variables
    """

    def __init__(
        self,
        obs_dim,
        action_dim,
        stoch_dim=32,
        deter_dim=512,
        hidden_dim=512,
        num_categories=32,
        num_classes=32,
        embed_dim=512
    ):
        super(RSSM, self).__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.stoch_dim = stoch_dim  # Number of categorical variables
        self.deter_dim = deter_dim  # Deterministic state dimension
        self.hidden_dim = hidden_dim
        self.num_categories = num_categories  # Stochastic dimensions
        self.num_classes = num_classes  # Classes per categorical
        self.embed_dim = embed_dim

        # Observation encoder
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ELU()
        )

        # Dynamics: predict deterministic state from prev state and action
        self.dynamics = nn.GRUCell(
            stoch_dim * num_classes + action_dim,
            deter_dim
        )

        # Prior: predict stochastic state from deterministic state
        self.prior = nn.Sequential(
            nn.Linear(deter_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, stoch_dim * num_classes)
        )

        # Posterior: predict stochastic state from deter state and observation
        self.posterior = nn.Sequential(
            nn.Linear(deter_dim + embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, stoch_dim * num_classes)
        )

        # Observation decoder
        self.obs_decoder = nn.Sequential(
            nn.Linear(deter_dim + stoch_dim * num_classes, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, obs_dim)
        )

        # Reward predictor
        self.reward_model = nn.Sequential(
            nn.Linear(deter_dim + stoch_dim * num_classes, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1)
        )

        # Discount predictor (continue flag)
        self.discount_model = nn.Sequential(
            nn.Linear(deter_dim + stoch_dim * num_classes, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1)
        )

    def initial_state(self, batch_size, device):
        """Initialize state at the beginning of a sequence"""
        deter = torch.zeros(batch_size, self.deter_dim).to(device)
        stoch = torch.zeros(batch_size, self.stoch_dim, self.num_classes).to(device)
        return {'deter': deter, 'stoch': stoch}

    def get_stoch_dist(self, logits):
        """Get categorical distribution from logits"""
        # Reshape to (batch, stoch_dim, num_classes)
        logits = logits.reshape(-1, self.stoch_dim, self.num_classes)
        return dist.OneHotCategorical(logits=logits)

    def get_stoch_sample(self, logits):
        """Sample from categorical distribution"""
        dist_obj = self.get_stoch_dist(logits)
        sample = dist_obj.sample()
        return sample

    def flatten_stoch(self, stoch):
        """Flatten stochastic state for concatenation"""
        return stoch.reshape(-1, self.stoch_dim * self.num_classes)

    def dynamics_step(self, prev_state, action):
        """
        Dynamics step: predict next deterministic state

        Args:
            prev_state: dict with 'deter' and 'stoch'
            action: action taken

        Returns:
            deter: next deterministic state
        """
        # Flatten stochastic state
        stoch_flat = self.flatten_stoch(prev_state['stoch'])

        # Concatenate with action
        x = torch.cat([stoch_flat, action], dim=-1)

        # GRU dynamics
        deter = self.dynamics(x, prev_state['deter'])

        return deter

    def prior_step(self, deter):
        """
        Prior: predict stochastic state from deterministic state

        Args:
            deter: deterministic state

        Returns:
            stoch_dist: distribution over stochastic state
            stoch: sampled stochastic state
        """
        logits = self.prior(deter)
        stoch_dist = self.get_stoch_dist(logits)
        stoch = stoch_dist.sample()
        return stoch_dist, stoch

    def posterior_step(self, deter, obs_embed):
        """
        Posterior: predict stochastic state from deter state and observation

        Args:
            deter: deterministic state
            obs_embed: embedded observation

        Returns:
            stoch_dist: distribution over stochastic state
            stoch: sampled stochastic state
        """
        x = torch.cat([deter, obs_embed], dim=-1)
        logits = self.posterior(x)
        stoch_dist = self.get_stoch_dist(logits)
        stoch = stoch_dist.sample()
        return stoch_dist, stoch

    def observe(self, obs_seq, action_seq, prev_state=None):
        """
        Observe a sequence and compute posterior states

        Args:
            obs_seq: (batch, seq_len, obs_dim)
            action_seq: (batch, seq_len, action_dim)
            prev_state: initial state (optional)

        Returns:
            post_states: list of posterior states
            prior_states: list of prior states
        """
        batch_size, seq_len = obs_seq.shape[:2]
        device = obs_seq.device

        if prev_state is None:
            prev_state = self.initial_state(batch_size, device)

        # Encode all observations
        obs_embed_seq = self.obs_encoder(obs_seq.reshape(-1, self.obs_dim))
        obs_embed_seq = obs_embed_seq.reshape(batch_size, seq_len, -1)

        post_states = []
        prior_states = []

        for t in range(seq_len):
            # Dynamics: predict deterministic state
            deter = self.dynamics_step(prev_state, action_seq[:, t])

            # Prior: predict stochastic state from deterministic
            prior_dist, prior_stoch = self.prior_step(deter)

            # Posterior: predict stochastic state from deter + observation
            post_dist, post_stoch = self.posterior_step(deter, obs_embed_seq[:, t])

            # Store states
            prior_state = {'deter': deter, 'stoch': prior_stoch, 'dist': prior_dist}
            post_state = {'deter': deter, 'stoch': post_stoch, 'dist': post_dist}

            prior_states.append(prior_state)
            post_states.append(post_state)

            # Update prev_state for next iteration
            prev_state = {'deter': deter, 'stoch': post_stoch}

        return post_states, prior_states

    def imagine(self, action_seq, init_state):
        """
        Imagine future states by rolling out the model

        Args:
            action_seq: (batch, horizon, action_dim)
            init_state: initial state

        Returns:
            imagined_states: list of imagined states
        """
        batch_size, horizon = action_seq.shape[:2]

        imagined_states = []
        state = init_state

        for t in range(horizon):
            # Dynamics
            deter = self.dynamics_step(state, action_seq[:, t])

            # Prior (no posterior during imagination)
            prior_dist, prior_stoch = self.prior_step(deter)

            state = {'deter': deter, 'stoch': prior_stoch, 'dist': prior_dist}
            imagined_states.append(state)

        return imagined_states

    def decode_obs(self, state):
        """Decode observation from state"""
        stoch_flat = self.flatten_stoch(state['stoch'])
        x = torch.cat([state['deter'], stoch_flat], dim=-1)
        return self.obs_decoder(x)

    def predict_reward(self, state):
        """Predict reward from state"""
        stoch_flat = self.flatten_stoch(state['stoch'])
        x = torch.cat([state['deter'], stoch_flat], dim=-1)
        return self.reward_model(x)

    def predict_discount(self, state):
        """Predict discount (continue) from state"""
        stoch_flat = self.flatten_stoch(state['stoch'])
        x = torch.cat([state['deter'], stoch_flat], dim=-1)
        return torch.sigmoid(self.discount_model(x))

    def get_state_feature(self, state):
        """Get feature vector from state for actor/critic"""
        stoch = state['stoch']
        deter = state['deter']

        # Handle both batched and unbatched stoch
        if len(stoch.shape) == 3:
            # Batched: (batch, stoch_dim, num_classes)
            stoch_flat = stoch.reshape(stoch.shape[0], -1)
        elif len(stoch.shape) == 2:
            # Unbatched: (stoch_dim, num_classes)
            stoch_flat = stoch.reshape(-1)
        else:
            raise ValueError(f"Unexpected stoch shape: {stoch.shape}")

        return torch.cat([deter, stoch_flat], dim=-1)


class DreamerV2WorldModel:
    """
    Complete DreamerV2 World Model with training utilities
    """

    def __init__(
        self,
        obs_dim,
        action_dim,
        stoch_dim=32,
        deter_dim=512,
        hidden_dim=512,
        num_classes=32,
        learning_rate=3e-4,
        kl_scale=1.0,
        kl_balance=0.8,
        free_nats=1.0,
        device=None
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.kl_scale = kl_scale
        self.kl_balance = kl_balance
        self.free_nats = free_nats

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        # Create RSSM
        self.rssm = RSSM(
            obs_dim=obs_dim,
            action_dim=action_dim,
            stoch_dim=stoch_dim,
            deter_dim=deter_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes
        ).to(self.device)

        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.rssm.parameters(),
            lr=learning_rate
        )

    def compute_balanced_kl(self, post_dist, prior_dist):
        """
        Compute balanced KL divergence with free nats

        Args:
            post_dist: posterior distribution
            prior_dist: prior distribution

        Returns:
            balanced_kl: scalar KL loss
        """
        # KL(posterior || prior) - gradient flows through posterior
        kl_post = dist.kl_divergence(post_dist, prior_dist)
        kl_post = kl_post.mean()
        kl_post = torch.maximum(
            kl_post,
            torch.tensor(self.free_nats).to(self.device)
        )

        # KL(posterior || prior) - gradient flows through prior
        # Detach posterior logits
        post_logits_detached = post_dist.logits.detach()
        post_dist_detached = dist.OneHotCategorical(logits=post_logits_detached)

        kl_prior = dist.kl_divergence(post_dist_detached, prior_dist)
        kl_prior = kl_prior.mean()
        kl_prior = torch.maximum(
            kl_prior,
            torch.tensor(self.free_nats).to(self.device)
        )

        # Balanced combination
        balanced_kl = (
            self.kl_balance * kl_post +
            (1 - self.kl_balance) * kl_prior
        )

        return balanced_kl

    def train_step(self, obs_seq, action_seq, reward_seq, done_seq):
        """
        Single training step on a batch of sequences

        Args:
            obs_seq: (batch, seq_len, obs_dim)
            action_seq: (batch, seq_len, action_dim)
            reward_seq: (batch, seq_len, 1)
            done_seq: (batch, seq_len, 1)

        Returns:
            losses: dictionary of loss values
        """
        batch_size, seq_len = obs_seq.shape[:2]

        # Convert to tensors
        obs_seq = torch.FloatTensor(obs_seq).to(self.device)
        action_seq = torch.FloatTensor(action_seq).to(self.device)
        reward_seq = torch.FloatTensor(reward_seq).to(self.device)
        done_seq = torch.FloatTensor(done_seq).to(self.device)

        # Forward pass through RSSM
        post_states, prior_states = self.rssm.observe(obs_seq, action_seq)

        # Compute losses
        obs_loss = 0
        reward_loss = 0
        discount_loss = 0
        kl_loss = 0

        for t in range(seq_len):
            post_state = post_states[t]
            prior_state = prior_states[t]

            # Observation reconstruction loss
            obs_pred = self.rssm.decode_obs(post_state)
            obs_loss += F.mse_loss(obs_pred, obs_seq[:, t])

            # Reward prediction loss
            reward_pred = self.rssm.predict_reward(post_state)
            reward_loss += F.mse_loss(reward_pred, reward_seq[:, t])

            # Discount prediction loss (continue = 1 - done)
            discount_pred = self.rssm.predict_discount(post_state)
            discount_target = 1.0 - done_seq[:, t]
            discount_loss += F.binary_cross_entropy(
                discount_pred, discount_target
            )

            # KL divergence loss (with balancing)
            post_dist = post_state['dist']
            prior_dist = prior_state['dist']

            # Use balanced KL helper method
            balanced_kl = self.compute_balanced_kl(post_dist, prior_dist)
            kl_loss += balanced_kl

        # Average losses
        obs_loss = obs_loss / seq_len
        reward_loss = reward_loss / seq_len
        discount_loss = discount_loss / seq_len
        kl_loss = kl_loss / seq_len

        # Total loss
        total_loss = (
            obs_loss +
            reward_loss +
            discount_loss +
            self.kl_scale * kl_loss
        )

        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.rssm.parameters(), 100.0)
        self.optimizer.step()

        return {
            'total_loss': total_loss.item(),
            'obs_loss': obs_loss.item(),
            'reward_loss': reward_loss.item(),
            'discount_loss': discount_loss.item(),
            'kl_loss': kl_loss.item()
        }

    def save(self, path):
        """Save model"""
        torch.save({
            'rssm': self.rssm.state_dict(),
            'optimizer': self.optimizer.state_dict()
        }, path)

    def load(self, path):
        """Load model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.rssm.load_state_dict(checkpoint['rssm'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])