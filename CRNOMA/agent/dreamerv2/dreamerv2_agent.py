"""
DreamerV2 Actor-Critic
Learns entirely from imagined trajectories in latent space
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as dist
import numpy as np


class DreamerV2Actor(nn.Module):
    """Actor network for DreamerV2"""

    def __init__(self, feature_dim, action_dim, hidden_dim=512, num_layers=4):
        super(DreamerV2Actor, self).__init__()

        layers = []
        in_dim = feature_dim

        for i in range(num_layers):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ELU()
            ])
            in_dim = hidden_dim

        self.network = nn.Sequential(*layers)

        # Output layer for continuous actions (mean and std)
        self.mean_layer = nn.Linear(hidden_dim, action_dim)
        self.std_layer = nn.Linear(hidden_dim, action_dim)

        # Initialize output layers
        self.mean_layer.weight.data.uniform_(-1e-3, 1e-3)
        self.mean_layer.bias.data.uniform_(-1e-3, 1e-3)
        self.std_layer.weight.data.uniform_(-1e-3, 1e-3)
        self.std_layer.bias.data.uniform_(-1e-3, 1e-3)

    def forward(self, features):
        """
        Forward pass

        Args:
            features: latent state features

        Returns:
            action_dist: distribution over actions
        """
        x = self.network(features)

        mean = torch.sigmoid(self.mean_layer(x))  # Actions in [0, 1]
        std = F.softplus(self.std_layer(x)) + 0.1  # Minimum std

        # Normal distribution
        action_dist = dist.Normal(mean, std)

        return action_dist

    def sample(self, features):
        """Sample action from policy"""
        action_dist = self.forward(features)
        action = action_dist.rsample()  # Reparameterized sample
        action = torch.clamp(action, 0, 1)  # Ensure in valid range
        return action, action_dist


class DreamerV2Critic(nn.Module):
    """Critic network for DreamerV2"""

    def __init__(self, feature_dim, hidden_dim=512, num_layers=4):
        super(DreamerV2Critic, self).__init__()

        layers = []
        in_dim = feature_dim

        for i in range(num_layers):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ELU()
            ])
            in_dim = hidden_dim

        layers.append(nn.Linear(hidden_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, features):
        """
        Forward pass

        Args:
            features: latent state features

        Returns:
            value: predicted value
        """
        return self.network(features)


class DreamerV2Agent:
    """
    Complete DreamerV2 Agent
    Learns actor-critic entirely from imagined trajectories
    """

    def __init__(
        self,
        rssm,
        action_dim,
        actor_lr=3e-5,
        critic_lr=3e-4,
        gamma=0.99,
        lambda_=0.95,
        imagination_horizon=15,
        actor_ent=3e-4,
        device=None
    ):
        self.rssm = rssm
        self.action_dim = action_dim
        self.gamma = gamma
        self.lambda_ = lambda_
        self.imagination_horizon = imagination_horizon
        self.actor_ent = actor_ent

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        # Get feature dimension from RSSM
        feature_dim = rssm.deter_dim + rssm.stoch_dim * rssm.num_classes

        # Create actor and critic
        self.actor = DreamerV2Actor(feature_dim, action_dim).to(self.device)
        self.critic = DreamerV2Critic(feature_dim).to(self.device)

        # Optimizers
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=actor_lr
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=critic_lr
        )

    def compute_lambda_returns(self, rewards, values, discounts):
        """
        Compute λ-returns for advantage estimation

        Args:
            rewards: (horizon,)
            values: (horizon + 1,)
            discounts: (horizon,)

        Returns:
            lambda_returns: (horizon,)
        """
        horizon = len(rewards)
        lambda_returns = torch.zeros_like(rewards)

        # Bootstrap from last value
        last_value = values[-1]

        # Compute returns backwards
        for t in reversed(range(horizon)):
            if t == horizon - 1:
                lambda_returns[t] = rewards[t] + discounts[t] * last_value
            else:
                delta = rewards[t] + discounts[t] * values[t + 1] - values[t]
                lambda_returns[t] = (
                    rewards[t] +
                    discounts[t] * (
                        (1 - self.lambda_) * values[t + 1] +
                        self.lambda_ * lambda_returns[t + 1]
                    )
                )

        return lambda_returns

    def imagine_trajectory(self, initial_states, batch_size):
        """
        Imagine a trajectory starting from initial states

        Args:
            initial_states: list of initial states from replay buffer
            batch_size: number of trajectories to imagine

        Returns:
            features: (horizon, batch_size, feature_dim)
            actions: (horizon, batch_size, action_dim)
            rewards: (horizon, batch_size)
            discounts: (horizon, batch_size)
        """
        # Sample random initial states
        indices = np.random.randint(0, len(initial_states), batch_size)

        # Stack states properly
        deter_list = []
        stoch_list = []

        for i in indices:
            deter_list.append(initial_states[i]['deter'])
            stoch_list.append(initial_states[i]['stoch'])

        # Stack into batched tensors
        init_state_batch = {
            'deter': torch.stack(deter_list).squeeze(1),  # Remove extra dimension if present
            'stoch': torch.stack(stoch_list).squeeze(1)   # Remove extra dimension if present
        }

        features_list = []
        actions_list = []
        rewards_list = []
        discounts_list = []

        state = init_state_batch

        for t in range(self.imagination_horizon):
            # Get features
            features = self.rssm.get_state_feature(state)
            features_list.append(features)

            # Sample action from actor
            with torch.no_grad():
                action, _ = self.actor.sample(features)
            actions_list.append(action)

            # Predict next state
            deter = self.rssm.dynamics_step(state, action)
            prior_dist, prior_stoch = self.rssm.prior_step(deter)

            state = {'deter': deter, 'stoch': prior_stoch, 'dist': prior_dist}

            # Predict reward and discount
            reward = self.rssm.predict_reward(state).squeeze(-1)
            discount = self.rssm.predict_discount(state).squeeze(-1)

            rewards_list.append(reward)
            discounts_list.append(discount * self.gamma)

        # Stack into tensors
        features = torch.stack(features_list)  # (horizon, batch, feature_dim)
        actions = torch.stack(actions_list)
        rewards = torch.stack(rewards_list)
        discounts = torch.stack(discounts_list)

        return features, actions, rewards, discounts

    def update_critic(self, features, lambda_returns):
        """
        Update critic using λ-returns

        Args:
            features: (horizon, batch_size, feature_dim)
            lambda_returns: (horizon, batch_size)

        Returns:
            critic_loss: scalar loss
        """
        horizon, batch_size = features.shape[:2]

        # Flatten batch and time dimensions
        features_flat = features.reshape(-1, features.shape[-1])
        lambda_returns_flat = lambda_returns.reshape(-1, 1)

        # Predict values
        values_pred = self.critic(features_flat)

        # MSE loss
        critic_loss = F.mse_loss(values_pred, lambda_returns_flat)

        # Backward pass
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 100.0)
        self.critic_optimizer.step()

        return critic_loss.item()

    def update_actor(self, features, lambda_returns):
        """
        Update actor using policy gradient with entropy regularization

        Args:
            features: (horizon, batch_size, feature_dim)
            lambda_returns: (horizon, batch_size)

        Returns:
            actor_loss: scalar loss
        """
        horizon, batch_size = features.shape[:2]

        # IMPORTANT: Detach features to avoid backprop through critic
        # The actor should not update the world model
        features_detached = features.detach()
        features_flat = features_detached.reshape(-1, features_detached.shape[-1])

        # Get action distribution
        action_dist = self.actor(features_flat)

        # Sample actions (reparameterized)
        actions = action_dist.rsample()
        actions = torch.clamp(actions, 0, 1)

        # Compute log probabilities
        log_probs = action_dist.log_prob(actions).sum(dim=-1, keepdim=True)

        # Get values (detached, as targets)
        with torch.no_grad():
            values = self.critic(features_flat)

        # Compute advantages
        lambda_returns_flat = lambda_returns.reshape(-1, 1)
        advantages = lambda_returns_flat - values

        # Policy gradient loss (negative because we want to maximize)
        policy_loss = -(log_probs * advantages.detach()).mean()

        # Entropy bonus (encourage exploration)
        entropy = action_dist.entropy().mean()
        entropy_loss = -self.actor_ent * entropy

        # Total actor loss
        actor_loss = policy_loss + entropy_loss

        # Backward pass
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 100.0)
        self.actor_optimizer.step()

        return actor_loss.item(), policy_loss.item(), entropy.item()

    def train_step(self, initial_states, batch_size=16):
        """
        Single training step: imagine trajectories and update actor-critic

        Args:
            initial_states: list of states from replay buffer
            batch_size: number of trajectories to imagine

        Returns:
            losses: dictionary of loss values
        """
        # Imagine trajectories
        features, actions, rewards, discounts = self.imagine_trajectory(
            initial_states, batch_size
        )

        # Compute values for all states
        horizon, batch = features.shape[:2]

        with torch.no_grad():
            # Compute values for all imagined states + one more for bootstrapping
            values_list = []
            for t in range(horizon):
                values = self.critic(features[t])
                values_list.append(values.squeeze(-1))

            # Bootstrap value (last state)
            values_list.append(values_list[-1])  # Use last value as bootstrap
            values = torch.stack(values_list)

        # Compute λ-returns
        lambda_returns_list = []
        for b in range(batch):
            returns = self.compute_lambda_returns(
                rewards[:, b],
                values[:, b],
                discounts[:, b]
            )
            lambda_returns_list.append(returns)

        lambda_returns = torch.stack(lambda_returns_list, dim=1)

        # IMPORTANT: Detach lambda_returns since they were computed with no_grad
        # This ensures no gradient flow issues
        lambda_returns = lambda_returns.detach()

        # Update critic (uses features which will be updated)
        critic_loss = self.update_critic(features, lambda_returns)

        # Update actor (uses detached features to prevent double backward)
        actor_loss, policy_loss, entropy = self.update_actor(features, lambda_returns)

        return {
            'actor_loss': actor_loss,
            'policy_loss': policy_loss,
            'critic_loss': critic_loss,
            'entropy': entropy,
            'mean_reward': rewards.mean().item(),
            'mean_value': values[:-1].mean().item()
        }

    def select_action(self, state, deterministic=False):
        """
        Select action given current state

        Args:
            state: current RSSM state
            deterministic: if True, use mean action

        Returns:
            action: selected action
        """
        with torch.no_grad():
            features = self.rssm.get_state_feature(state)
            action_dist = self.actor(features)

            if deterministic:
                action = action_dist.mean
            else:
                action = action_dist.sample()

            action = torch.clamp(action, 0, 1)

        return action.cpu().numpy()

    def save(self, path):
        """Save actor-critic"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict()
        }, path)

    def load(self, path):
        """Load actor-critic"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])