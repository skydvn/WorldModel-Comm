"""
Training script for two-user CR-NOMA case
Generates Fig. 1 from the paper
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from ddpg_agent import DDPG
from environment import CRNOMAEnvironment


def train_two_user_case(
        num_episodes=2000,
        max_steps_per_episode=200,
        plot_interval=100,
        save_model=True,
        model_path='models/two_user_ddpg.pth'
):
    """
    Train DDPG agent on two-user CR-NOMA environment

    Args:
        num_episodes: Number of training episodes
        max_steps_per_episode: Maximum steps per episode
        plot_interval: Interval for plotting progress
        save_model: Whether to save the trained model
        model_path: Path to save model
    """
    # Initialize environment
    env = CRNOMAEnvironment(
        num_users=2,
        distance_near=10,
        distance_far=50,
        use_fading=False,  # No fading for two-user case
        min_rate_requirement=1.0,
        energy_weight=0.1,
        seed=42
    )

    # Initialize DDPG agent
    agent = DDPG(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        hidden_dim=400,
        actor_lr=1e-4,
        critic_lr=1e-3,
        gamma=0.99,
        tau=0.001,
        batch_size=64,
        buffer_size=100000
    )

    # Training metrics
    episode_rewards = []
    episode_sum_rates = []
    moving_avg_rewards = []
    moving_avg_sum_rates = []

    print("Starting training for two-user CR-NOMA case...")
    print(f"State dim: {env.state_dim}, Action dim: {env.action_dim}")
    print(f"Device: {agent.device}")

    # Training loop
    for episode in tqdm(range(num_episodes)):
        state = env.reset()
        episode_reward = 0
        episode_sum_rate = 0
        agent.noise.reset()

        for step in range(max_steps_per_episode):
            # Select action
            action = agent.select_action(state, add_noise=True)

            # Take step in environment
            next_state, reward, done, info = env.step(action)

            # Store transition
            agent.replay_buffer.add(state, action, reward, next_state, done)

            # Update agent
            agent.update()

            # Update metrics
            episode_reward += reward
            episode_sum_rate += info['sum_rate']

            state = next_state

        # Record episode metrics
        avg_reward = episode_reward / max_steps_per_episode
        avg_sum_rate = episode_sum_rate / max_steps_per_episode

        episode_rewards.append(avg_reward)
        episode_sum_rates.append(avg_sum_rate)

        # Calculate moving average (last 100 episodes)
        if episode >= 99:
            moving_avg_rewards.append(np.mean(episode_rewards[-100:]))
            moving_avg_sum_rates.append(np.mean(episode_sum_rates[-100:]))

        # Print progress
        if (episode + 1) % plot_interval == 0:
            print(f"\nEpisode {episode + 1}/{num_episodes}")
            print(f"Average Reward: {avg_reward:.4f}")
            print(f"Average Sum Rate: {avg_sum_rate:.4f} bits/s/Hz")
            if episode >= 99:
                print(f"Moving Avg Reward (100 ep): {moving_avg_rewards[-1]:.4f}")
                print(f"Moving Avg Sum Rate (100 ep): {moving_avg_sum_rates[-1]:.4f}")

    print("\nTraining completed!")

    # Save model
    if save_model:
        import os
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        agent.save(model_path)
        print(f"Model saved to {model_path}")

    # Plot results
    plot_training_results(
        episode_rewards,
        episode_sum_rates,
        moving_avg_rewards,
        moving_avg_sum_rates
    )

    # Evaluate trained agent
    evaluate_agent(env, agent)

    return agent, episode_rewards, episode_sum_rates


def plot_training_results(episode_rewards, episode_sum_rates, moving_avg_rewards, moving_avg_sum_rates):
    """Plot training results"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

    # Plot rewards
    ax1.plot(episode_rewards, alpha=0.3, label='Episode Reward')
    if len(moving_avg_rewards) > 0:
        x_moving = range(99, 99 + len(moving_avg_rewards))
        ax1.plot(x_moving, moving_avg_rewards, linewidth=2, label='Moving Avg (100 ep)')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Average Reward')
    ax1.set_title('Training Progress - Average Reward per Episode')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot sum rates
    ax2.plot(episode_sum_rates, alpha=0.3, label='Episode Sum Rate')
    if len(moving_avg_sum_rates) > 0:
        x_moving = range(99, 99 + len(moving_avg_sum_rates))
        ax2.plot(x_moving, moving_avg_sum_rates, linewidth=2, label='Moving Avg (100 ep)')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Sum Rate (bits/s/Hz)')
    ax2.set_title('Training Progress - Average Sum Rate per Episode')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_results_two_user.png', dpi=300, bbox_inches='tight')
    print("Training plot saved to 'training_results_two_user.png'")
    plt.show()


def evaluate_agent(env, agent, num_episodes=100):
    """Evaluate trained agent"""
    print("\n" + "=" * 50)
    print("Evaluating trained agent...")
    print("=" * 50)

    total_rewards = []
    total_sum_rates = []
    qos_satisfaction_count = 0

    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_sum_rate = 0
        qos_satisfied = True

        for step in range(200):
            action = agent.select_action(state, add_noise=False)
            next_state, reward, done, info = env.step(action)

            episode_reward += reward
            episode_sum_rate += info['sum_rate']
            qos_satisfied = qos_satisfied and info['qos_satisfied']

            state = next_state

        total_rewards.append(episode_reward / 200)
        total_sum_rates.append(episode_sum_rate / 200)
        if qos_satisfied:
            qos_satisfaction_count += 1

    print(f"\nEvaluation Results ({num_episodes} episodes):")
    print(f"Average Reward: {np.mean(total_rewards):.4f} ± {np.std(total_rewards):.4f}")
    print(f"Average Sum Rate: {np.mean(total_sum_rates):.4f} ± {np.std(total_sum_rates):.4f} bits/s/Hz")
    print(f"QoS Satisfaction Rate: {qos_satisfaction_count / num_episodes * 100:.2f}%")

    # Test with specific channel conditions
    print("\n" + "=" * 50)
    print("Testing with specific channel conditions:")
    print("=" * 50)

    state = env.reset()
    action = agent.select_action(state, add_noise=False)
    _, _, _, info = env.step(action)

    print(f"Channel gains: h1={state[0]:.6f}, h2={state[1]:.6f}")
    print(f"Power allocation: α1={action[0]:.4f}, α2={1 - action[0]:.4f}")
    print(f"User 1 rate: {info['R1']:.4f} bits/s/Hz")
    print(f"User 2 rate: {info['R2']:.4f} bits/s/Hz")
    print(f"Sum rate: {info['sum_rate']:.4f} bits/s/Hz")
    print(f"QoS satisfied: {info['qos_satisfied']}")


if __name__ == "__main__":
    # Set random seeds for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    # Train agent
    agent, rewards, sum_rates = train_two_user_case(
        num_episodes=2000,
        max_steps_per_episode=200,
        plot_interval=100,
        save_model=True
    )

    print("\nTraining complete! Model saved and results plotted.")