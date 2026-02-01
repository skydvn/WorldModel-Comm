"""
Training script for CR-NOMA with Rayleigh fading
Generates Figs. 2, 3, and 4 from the paper
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from ddpg_agent import DDPG
from environment import CRNOMAEnvironmentFading


def train_with_fading(
        num_episodes=5000,
        max_steps_per_episode=200,
        plot_interval=200,
        save_model=True,
        model_path='models/fading_ddpg.pth'
):
    """
    Train DDPG agent on CR-NOMA environment with Rayleigh fading

    Args:
        num_episodes: Number of training episodes
        max_steps_per_episode: Maximum steps per episode
        plot_interval: Interval for plotting progress
        save_model: Whether to save the trained model
        model_path: Path to save model
    """
    # Initialize environment with fading
    env = CRNOMAEnvironmentFading(
        num_users=2,
        distance_near=10,
        distance_far=50,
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
    actor_losses = []
    critic_losses = []

    print("Starting training for CR-NOMA with Rayleigh fading...")
    print(f"State dim: {env.state_dim}, Action dim: {env.action_dim}")
    print(f"Device: {agent.device}")

    # Training loop
    for episode in tqdm(range(num_episodes)):
        state = env.reset()
        episode_reward = 0
        episode_sum_rate = 0
        episode_actor_loss = 0
        episode_critic_loss = 0
        agent.noise.reset()

        for step in range(max_steps_per_episode):
            # Select action
            action = agent.select_action(state, add_noise=True)

            # Take step in environment
            next_state, reward, done, info = env.step(action)

            # Store transition
            agent.replay_buffer.add(state, action, reward, next_state, done)

            # Update agent
            losses = agent.update()
            if losses[0] is not None:
                episode_actor_loss += losses[0]
                episode_critic_loss += losses[1]

            # Update metrics
            episode_reward += reward
            episode_sum_rate += info['sum_rate']

            state = next_state

        # Record episode metrics
        avg_reward = episode_reward / max_steps_per_episode
        avg_sum_rate = episode_sum_rate / max_steps_per_episode

        episode_rewards.append(avg_reward)
        episode_sum_rates.append(avg_sum_rate)

        if episode_actor_loss > 0:
            actor_losses.append(episode_actor_loss / max_steps_per_episode)
            critic_losses.append(episode_critic_loss / max_steps_per_episode)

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
            if len(actor_losses) > 0:
                print(f"Actor Loss: {actor_losses[-1]:.4f}")
                print(f"Critic Loss: {critic_losses[-1]:.4f}")

    print("\nTraining completed!")

    # Save model
    if save_model:
        import os
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        agent.save(model_path)
        print(f"Model saved to {model_path}")

    # Plot results
    plot_fading_results(
        episode_rewards,
        episode_sum_rates,
        moving_avg_rewards,
        moving_avg_sum_rates,
        actor_losses,
        critic_losses
    )

    # Evaluate trained agent
    evaluate_fading_agent(env, agent)

    # Compare with baselines
    compare_with_baselines(env, agent)

    return agent, episode_rewards, episode_sum_rates


def plot_fading_results(episode_rewards, episode_sum_rates, moving_avg_rewards,
                        moving_avg_sum_rates, actor_losses, critic_losses):
    """Plot training results for fading case"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Plot rewards
    ax1 = axes[0, 0]
    ax1.plot(episode_rewards, alpha=0.3, label='Episode Reward', color='blue')
    if len(moving_avg_rewards) > 0:
        x_moving = range(99, 99 + len(moving_avg_rewards))
        ax1.plot(x_moving, moving_avg_rewards, linewidth=2, label='Moving Avg (100 ep)', color='red')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Average Reward')
    ax1.set_title('Training Progress - Reward')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot sum rates
    ax2 = axes[0, 1]
    ax2.plot(episode_sum_rates, alpha=0.3, label='Episode Sum Rate', color='green')
    if len(moving_avg_sum_rates) > 0:
        x_moving = range(99, 99 + len(moving_avg_sum_rates))
        ax2.plot(x_moving, moving_avg_sum_rates, linewidth=2, label='Moving Avg (100 ep)', color='red')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Sum Rate (bits/s/Hz)')
    ax2.set_title('Training Progress - Sum Rate')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot actor loss
    ax3 = axes[1, 0]
    if len(actor_losses) > 0:
        ax3.plot(actor_losses, alpha=0.7, color='purple')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Actor Loss')
        ax3.set_title('Actor Network Loss')
        ax3.grid(True, alpha=0.3)

    # Plot critic loss
    ax4 = axes[1, 1]
    if len(critic_losses) > 0:
        ax4.plot(critic_losses, alpha=0.7, color='orange')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Critic Loss')
        ax4.set_title('Critic Network Loss')
        ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_results_fading.png', dpi=300, bbox_inches='tight')
    print("Training plot saved to 'training_results_fading.png'")
    plt.show()


def evaluate_fading_agent(env, agent, num_episodes=1000):
    """Evaluate trained agent on fading environment"""
    print("\n" + "=" * 50)
    print("Evaluating trained agent on fading channels...")
    print("=" * 50)

    total_rewards = []
    total_sum_rates = []
    user1_rates = []
    user2_rates = []
    qos_satisfaction_count = 0
    power_allocations = []

    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_sum_rate = 0
        episode_r1 = 0
        episode_r2 = 0
        qos_satisfied = True

        for step in range(200):
            action = agent.select_action(state, add_noise=False)
            next_state, reward, done, info = env.step(action)

            episode_reward += reward
            episode_sum_rate += info['sum_rate']
            episode_r1 += info['R1']
            episode_r2 += info['R2']
            qos_satisfied = qos_satisfied and info['qos_satisfied']

            if step == 0:  # Record first action
                power_allocations.append(action[0])

            state = next_state

        total_rewards.append(episode_reward / 200)
        total_sum_rates.append(episode_sum_rate / 200)
        user1_rates.append(episode_r1 / 200)
        user2_rates.append(episode_r2 / 200)

        if qos_satisfied:
            qos_satisfaction_count += 1

    print(f"\nEvaluation Results ({num_episodes} episodes):")
    print(f"Average Reward: {np.mean(total_rewards):.4f} ± {np.std(total_rewards):.4f}")
    print(f"Average Sum Rate: {np.mean(total_sum_rates):.4f} ± {np.std(total_sum_rates):.4f} bits/s/Hz")
    print(f"Average User 1 Rate: {np.mean(user1_rates):.4f} ± {np.std(user1_rates):.4f} bits/s/Hz")
    print(f"Average User 2 Rate: {np.mean(user2_rates):.4f} ± {np.std(user2_rates):.4f} bits/s/Hz")
    print(f"QoS Satisfaction Rate: {qos_satisfaction_count / num_episodes * 100:.2f}%")
    print(f"Average Power Allocation α1: {np.mean(power_allocations):.4f} ± {np.std(power_allocations):.4f}")


def compare_with_baselines(env, agent, num_episodes=1000):
    """Compare DDPG with baseline strategies"""
    print("\n" + "=" * 50)
    print("Comparing with baseline strategies...")
    print("=" * 50)

    # DDPG results
    ddpg_sum_rates = []

    # Equal power allocation baseline
    equal_sum_rates = []

    # Random allocation baseline
    random_sum_rates = []

    # Fixed allocation (α1=0.3, α2=0.7)
    fixed_sum_rates = []

    for episode in range(num_episodes):
        state = env.reset()

        # DDPG
        action_ddpg = agent.select_action(state, add_noise=False)
        _, _, _, info_ddpg = env.step(action_ddpg)
        ddpg_sum_rates.append(info_ddpg['sum_rate'])

        # Equal power allocation
        state = env.state  # Reset to same state
        action_equal = np.array([0.5])
        _, _, _, info_equal = env.step(action_equal)
        equal_sum_rates.append(info_equal['sum_rate'])

        # Random allocation
        state = env.state
        action_random = np.random.uniform(0.2, 0.8, 1)
        _, _, _, info_random = env.step(action_random)
        random_sum_rates.append(info_random['sum_rate'])

        # Fixed allocation
        state = env.state
        action_fixed = np.array([0.3])
        _, _, _, info_fixed = env.step(action_fixed)
        fixed_sum_rates.append(info_fixed['sum_rate'])

    # Plot comparison
    fig, ax = plt.subplots(figsize=(10, 6))

    strategies = ['DDPG', 'Equal Power', 'Random', 'Fixed (0.3/0.7)']
    mean_rates = [
        np.mean(ddpg_sum_rates),
        np.mean(equal_sum_rates),
        np.mean(random_sum_rates),
        np.mean(fixed_sum_rates)
    ]
    std_rates = [
        np.std(ddpg_sum_rates),
        np.std(equal_sum_rates),
        np.std(random_sum_rates),
        np.std(fixed_sum_rates)
    ]

    x = np.arange(len(strategies))
    bars = ax.bar(x, mean_rates, yerr=std_rates, capsize=5, alpha=0.7,
                  color=['blue', 'green', 'orange', 'red'])

    ax.set_xlabel('Strategy')
    ax.set_ylabel('Average Sum Rate (bits/s/Hz)')
    ax.set_title('Comparison of Power Allocation Strategies')
    ax.set_xticks(x)
    ax.set_xticklabels(strategies)
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for i, (bar, mean, std) in enumerate(zip(bars, mean_rates, std_rates)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                f'{mean:.3f}±{std:.3f}',
                ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig('baseline_comparison.png', dpi=300, bbox_inches='tight')
    print("\nBaseline comparison plot saved to 'baseline_comparison.png'")
    plt.show()

    # Print numerical results
    print("\nBaseline Comparison Results:")
    print(f"DDPG:          {mean_rates[0]:.4f} ± {std_rates[0]:.4f} bits/s/Hz")
    print(f"Equal Power:   {mean_rates[1]:.4f} ± {std_rates[1]:.4f} bits/s/Hz")
    print(f"Random:        {mean_rates[2]:.4f} ± {std_rates[2]:.4f} bits/s/Hz")
    print(f"Fixed (0.3/0.7): {mean_rates[3]:.4f} ± {std_rates[3]:.4f} bits/s/Hz")

    improvement = (mean_rates[0] - mean_rates[1]) / mean_rates[1] * 100
    print(f"\nDDPG improvement over Equal Power: {improvement:.2f}%")


if __name__ == "__main__":
    # Set random seeds for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    # Train agent
    agent, rewards, sum_rates = train_with_fading(
        num_episodes=5000,
        max_steps_per_episode=200,
        plot_interval=200,
        save_model=True
    )

    print("\nTraining complete! Model saved and results plotted.")