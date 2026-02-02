"""
Training script for DreamerV2 on CR-NOMA
Implements the complete DreamerV2 algorithm with imagination-based learning
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
import os

from agent.dreamerv2.dreamerv2_rssm import RSSM, DreamerV2WorldModel
from agent.dreamerv2.dreamerv2_agent import DreamerV2Agent
from agent.dreamerv2.dreamerv2_buffer import DreamerV2ReplayBuffer
from environment import CRNOMAEnvironment


def train_dreamerv2(
        num_episodes=2000,
        steps_per_episode=200,
        seed_episodes=5,
        batch_size=16,
        sequence_length=50,
        train_steps_per_episode=100,
        imagination_batch_size=16,
        save_model=True,
        model_path='models/dreamerv2_crnoma.pth'
):
    """
    Train DreamerV2 on CR-NOMA environment

    Args:
        num_episodes: Total number of episodes
        steps_per_episode: Steps per episode
        seed_episodes: Initial random episodes for seeding buffer
        batch_size: Batch size for world model training
        sequence_length: Length of sequences for training
        train_steps_per_episode: World model training steps per episode
        imagination_batch_size: Batch size for imagined trajectories
        save_model: Whether to save trained models
        model_path: Path to save models
    """
    # Set random seeds
    np.random.seed(42)
    torch.manual_seed(42)

    # Create environment
    env = CRNOMAEnvironment(
        num_users=2,
        distance_near=10,
        distance_far=50,
        use_fading=True,
        min_rate_requirement=1.0,
        energy_weight=0.1,
        seed=42
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create world model
    world_model = DreamerV2WorldModel(
        obs_dim=env.state_dim,
        action_dim=env.action_dim,
        stoch_dim=32,
        deter_dim=512,
        hidden_dim=512,
        num_classes=32,
        learning_rate=3e-4,
        device=device
    )

    # Create agent
    agent = DreamerV2Agent(
        rssm=world_model.rssm,
        action_dim=env.action_dim,
        actor_lr=3e-5,
        critic_lr=3e-4,
        gamma=0.99,
        lambda_=0.95,
        imagination_horizon=15,
        actor_ent=3e-4,
        device=device
    )

    # Create replay buffer
    replay_buffer = DreamerV2ReplayBuffer(
        capacity=100,
        sequence_length=sequence_length
    )

    # Metrics
    episode_rewards = []
    episode_sum_rates = []
    world_model_losses = []
    actor_losses = []
    critic_losses = []

    print("=" * 70)
    print("DreamerV2 Training on CR-NOMA")
    print("=" * 70)
    print(f"Environment: CR-NOMA (2 users, fading channels)")
    print(f"State dim: {env.state_dim}, Action dim: {env.action_dim}")
    print(f"Device: {device}")
    print(f"Stochastic dim: {world_model.rssm.stoch_dim}")
    print(f"Deterministic dim: {world_model.rssm.deter_dim}")
    print(f"Sequence length: {sequence_length}")
    print(f"Imagination horizon: {agent.imagination_horizon}")
    print("=" * 70)

    # Seed replay buffer with random episodes
    print(f"\nSeeding replay buffer with {seed_episodes} random episodes...")
    for ep in tqdm(range(seed_episodes)):
        obs = env.reset()
        for step in range(steps_per_episode):
            action = np.random.uniform(0, 1, env.action_dim)
            next_obs, reward, done, _ = env.step(action)
            replay_buffer.add(obs, action, reward, done)
            obs = next_obs
        replay_buffer.finish_episode()

    print(f"Buffer seeded with {replay_buffer.total_steps()} steps")

    # Main training loop
    print("\nStarting main training loop...")

    for episode in tqdm(range(num_episodes)):
        obs = env.reset()
        episode_reward = 0
        episode_sum_rate = 0

        # Initialize RSSM state
        state = world_model.rssm.initial_state(1, device)

        for step in range(steps_per_episode):
            # Convert obs to state through RSSM
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)
            obs_embed = world_model.rssm.obs_encoder(obs_tensor)

            # Update state with observation
            post_dist, post_stoch = world_model.rssm.posterior_step(
                state['deter'], obs_embed
            )
            state['stoch'] = post_stoch

            # Select action
            action = agent.select_action(state)

            # Take step in environment
            next_obs, reward, done, info = env.step(action[0])

            # Store in replay buffer
            replay_buffer.add(obs, action[0], reward, done)

            # Update state for next step
            action_tensor = torch.FloatTensor(action).to(device)
            deter = world_model.rssm.dynamics_step(state, action_tensor)
            state['deter'] = deter

            # Update metrics
            episode_reward += reward
            episode_sum_rate += info['sum_rate']

            obs = next_obs

        # Finish episode
        replay_buffer.finish_episode()

        # Record metrics
        episode_rewards.append(episode_reward / steps_per_episode)
        episode_sum_rates.append(episode_sum_rate / steps_per_episode)

        # Train world model
        if replay_buffer.size() >= batch_size:
            wm_losses_accum = {
                'total_loss': 0,
                'obs_loss': 0,
                'reward_loss': 0,
                'discount_loss': 0,
                'kl_loss': 0
            }

            for _ in range(train_steps_per_episode):
                batch = replay_buffer.sample(batch_size)
                if batch is not None:
                    obs_seq, action_seq, reward_seq, done_seq = batch
                    losses = world_model.train_step(
                        obs_seq, action_seq, reward_seq, done_seq
                    )

                    for key in wm_losses_accum:
                        wm_losses_accum[key] += losses[key]

            # Average losses
            for key in wm_losses_accum:
                wm_losses_accum[key] /= train_steps_per_episode

            world_model_losses.append(wm_losses_accum['total_loss'])

        # Train actor-critic through imagination
        if episode >= seed_episodes and replay_buffer.size() >= batch_size:
            # Collect initial states from replay buffer
            initial_states = []
            for _ in range(50):  # Collect 50 initial states
                batch = replay_buffer.sample(1)
                if batch is not None:
                    obs_seq, action_seq, _, _ = batch

                    # Get first state
                    obs_seq_torch = torch.FloatTensor(obs_seq).to(device)
                    action_seq_torch = torch.FloatTensor(action_seq).to(device)

                    with torch.no_grad():
                        post_states, _ = world_model.rssm.observe(
                            obs_seq_torch, action_seq_torch
                        )
                        initial_states.append(post_states[0])

            if len(initial_states) > 0:
                # Train actor-critic
                ac_losses = agent.train_step(initial_states, imagination_batch_size)
                actor_losses.append(ac_losses['actor_loss'])
                critic_losses.append(ac_losses['critic_loss'])

        # Logging
        if (episode + 1) % 50 == 0:
            print(f"\nEpisode {episode + 1}/{num_episodes}")
            print(f"  Avg Reward: {episode_rewards[-1]:.4f}")
            print(f"  Avg Sum Rate: {episode_sum_rates[-1]:.4f} bits/s/Hz")

            if len(world_model_losses) > 0:
                print(f"  World Model Loss: {world_model_losses[-1]:.4f}")
            if len(actor_losses) > 0:
                print(f"  Actor Loss: {actor_losses[-1]:.4f}")
                print(f"  Critic Loss: {critic_losses[-1]:.4f}")

    print("\nTraining completed!")

    # Save models
    if save_model:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        world_model.save(model_path.replace('.pth', '_world_model.pth'))
        agent.save(model_path.replace('.pth', '_agent.pth'))
        print(f"Models saved to {os.path.dirname(model_path)}")

    # Plot results
    plot_dreamerv2_results(
        episode_rewards,
        episode_sum_rates,
        world_model_losses,
        actor_losses,
        critic_losses
    )

    # Evaluate
    evaluate_dreamerv2(env, world_model, agent)

    return world_model, agent, episode_rewards, episode_sum_rates


def plot_dreamerv2_results(
        episode_rewards,
        episode_sum_rates,
        world_model_losses,
        actor_losses,
        critic_losses
):
    """Plot training results"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Rewards
    ax = axes[0, 0]
    ax.plot(episode_rewards, alpha=0.6, label='Episode Reward')
    if len(episode_rewards) >= 100:
        smoothed = np.convolve(episode_rewards, np.ones(100) / 100, mode='valid')
        ax.plot(range(99, len(episode_rewards)), smoothed,
                linewidth=2, label='Smoothed (100 ep)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Average Reward')
    ax.set_title('Training Progress - Reward')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Sum rates
    ax = axes[0, 1]
    ax.plot(episode_sum_rates, alpha=0.6, label='Episode Sum Rate', color='green')
    if len(episode_sum_rates) >= 100:
        smoothed = np.convolve(episode_sum_rates, np.ones(100) / 100, mode='valid')
        ax.plot(range(99, len(episode_sum_rates)), smoothed,
                linewidth=2, label='Smoothed (100 ep)', color='darkgreen')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Sum Rate (bits/s/Hz)')
    ax.set_title('Training Progress - Sum Rate')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # World model loss
    ax = axes[0, 2]
    if len(world_model_losses) > 0:
        ax.plot(world_model_losses, alpha=0.7, color='purple')
        ax.set_xlabel('Update')
        ax.set_ylabel('Loss')
        ax.set_title('World Model Loss')
        ax.grid(True, alpha=0.3)

    # Actor loss
    ax = axes[1, 0]
    if len(actor_losses) > 0:
        ax.plot(actor_losses, alpha=0.7, color='blue')
        ax.set_xlabel('Update')
        ax.set_ylabel('Loss')
        ax.set_title('Actor Loss')
        ax.grid(True, alpha=0.3)

    # Critic loss
    ax = axes[1, 1]
    if len(critic_losses) > 0:
        ax.plot(critic_losses, alpha=0.7, color='orange')
        ax.set_xlabel('Update')
        ax.set_ylabel('Loss')
        ax.set_title('Critic Loss')
        ax.grid(True, alpha=0.3)

    # Summary stats
    ax = axes[1, 2]
    ax.axis('off')

    stats_text = "Training Summary\n" + "=" * 40 + "\n\n"
    if len(episode_rewards) > 0:
        stats_text += f"Final Avg Reward: {episode_rewards[-1]:.4f}\n"
        stats_text += f"Final Avg Sum Rate: {episode_sum_rates[-1]:.4f}\n\n"
    stats_text += f"Total Episodes: {len(episode_rewards)}\n"
    if len(world_model_losses) > 0:
        stats_text += f"WM Updates: {len(world_model_losses)}\n"
    if len(actor_losses) > 0:
        stats_text += f"AC Updates: {len(actor_losses)}\n"

    ax.text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
            verticalalignment='center')

    plt.tight_layout()
    plt.savefig('training_results_dreamerv2.png', dpi=300, bbox_inches='tight')
    print("Training plot saved to 'training_results_dreamerv2.png'")
    plt.show()


def evaluate_dreamerv2(env, world_model, agent, num_episodes=50):
    """Evaluate trained DreamerV2 agent"""
    print("\n" + "=" * 70)
    print("Evaluating DreamerV2 Agent...")
    print("=" * 70)

    device = world_model.device
    total_rewards = []
    total_sum_rates = []

    for ep in range(num_episodes):
        obs = env.reset()
        episode_reward = 0
        episode_sum_rate = 0

        state = world_model.rssm.initial_state(1, device)

        for step in range(200):
            # Update state with observation
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)
            obs_embed = world_model.rssm.obs_encoder(obs_tensor)

            with torch.no_grad():
                post_dist, post_stoch = world_model.rssm.posterior_step(
                    state['deter'], obs_embed
                )
                state['stoch'] = post_stoch

            # Select action (deterministic)
            action = agent.select_action(state, deterministic=True)

            # Take step
            next_obs, reward, done, info = env.step(action[0])

            # Update state
            action_tensor = torch.FloatTensor(action).to(device)
            with torch.no_grad():
                deter = world_model.rssm.dynamics_step(state, action_tensor)
                state['deter'] = deter

            episode_reward += reward
            episode_sum_rate += info['sum_rate']

            obs = next_obs

        total_rewards.append(episode_reward / 200)
        total_sum_rates.append(episode_sum_rate / 200)

    print(f"\nEvaluation Results ({num_episodes} episodes):")
    print(f"Average Reward: {np.mean(total_rewards):.4f} ± {np.std(total_rewards):.4f}")
    print(f"Average Sum Rate: {np.mean(total_sum_rates):.4f} ± {np.std(total_sum_rates):.4f} bits/s/Hz")


if __name__ == "__main__":
    train_dreamerv2(
        num_episodes=2000,
        steps_per_episode=200,
        seed_episodes=5,
        batch_size=16,
        sequence_length=50,
        train_steps_per_episode=100,
        imagination_batch_size=16,
        save_model=True
    )

    print("\nDreamerV2 training complete!")