"""
Replay Buffer for DreamerV2
Stores full episodes for sequence-based training
"""

import numpy as np
from collections import deque
import random


class Episode:
    """Single episode storage"""

    def __init__(self):
        self.observations = []
        self.actions = []
        self.rewards = []
        self.dones = []

    def add(self, obs, action, reward, done):
        """Add transition to episode"""
        self.observations.append(obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)

    def __len__(self):
        return len(self.observations)

    def get_sequence(self, start_idx, length):
        """
        Get a sequence starting from start_idx

        Args:
            start_idx: starting index
            length: sequence length

        Returns:
            obs_seq, action_seq, reward_seq, done_seq
        """
        end_idx = min(start_idx + length, len(self))

        obs_seq = np.array(self.observations[start_idx:end_idx])
        action_seq = np.array(self.actions[start_idx:end_idx])
        reward_seq = np.array(self.rewards[start_idx:end_idx])
        done_seq = np.array(self.dones[start_idx:end_idx])

        return obs_seq, action_seq, reward_seq, done_seq


class DreamerV2ReplayBuffer:
    """
    Replay buffer for DreamerV2
    Stores complete episodes and samples sequences
    """

    def __init__(self, capacity=100, sequence_length=50):
        """
        Args:
            capacity: maximum number of episodes to store
            sequence_length: length of sequences to sample
        """
        self.capacity = capacity
        self.sequence_length = sequence_length
        self.episodes = deque(maxlen=capacity)
        self.current_episode = Episode()

    def add(self, obs, action, reward, done):
        """Add transition to current episode"""
        self.current_episode.add(obs, action, reward, done)

        if done:
            # Episode finished, store it
            if len(self.current_episode) > 0:
                self.episodes.append(self.current_episode)
            self.current_episode = Episode()

    def finish_episode(self):
        """Manually finish current episode (for non-episodic tasks)"""
        if len(self.current_episode) > 0:
            self.episodes.append(self.current_episode)
        self.current_episode = Episode()

    def sample(self, batch_size):
        """
        Sample batch of sequences

        Args:
            batch_size: number of sequences to sample

        Returns:
            obs_batch, action_batch, reward_batch, done_batch
            Each has shape (batch_size, sequence_length, ...)
        """
        if len(self.episodes) == 0:
            return None

        obs_batch = []
        action_batch = []
        reward_batch = []
        done_batch = []

        for _ in range(batch_size):
            # Sample random episode
            episode = random.choice(self.episodes)

            if len(episode) < self.sequence_length:
                # Episode too short, start from beginning
                start_idx = 0
                obs_seq, action_seq, reward_seq, done_seq = episode.get_sequence(
                    start_idx, self.sequence_length
                )

                # Pad if necessary
                if len(obs_seq) < self.sequence_length:
                    pad_len = self.sequence_length - len(obs_seq)
                    obs_seq = np.concatenate([
                        obs_seq,
                        np.zeros((pad_len,) + obs_seq.shape[1:])
                    ])
                    action_seq = np.concatenate([
                        action_seq,
                        np.zeros((pad_len,) + action_seq.shape[1:])
                    ])
                    reward_seq = np.concatenate([
                        reward_seq,
                        np.zeros(pad_len)
                    ])
                    done_seq = np.concatenate([
                        done_seq,
                        np.ones(pad_len)  # Mark padded steps as done
                    ])
            else:
                # Sample random start index
                max_start = len(episode) - self.sequence_length
                start_idx = random.randint(0, max_start)
                obs_seq, action_seq, reward_seq, done_seq = episode.get_sequence(
                    start_idx, self.sequence_length
                )

            obs_batch.append(obs_seq)
            action_batch.append(action_seq)
            reward_batch.append(reward_seq)
            done_batch.append(done_seq)

        return (
            np.array(obs_batch),
            np.array(action_batch),
            np.array(reward_batch).reshape(batch_size, self.sequence_length, 1),
            np.array(done_batch).reshape(batch_size, self.sequence_length, 1)
        )

    def size(self):
        """Return number of episodes"""
        return len(self.episodes)

    def total_steps(self):
        """Return total number of steps across all episodes"""
        return sum(len(ep) for ep in self.episodes)


class DreamerV2DataLoader:
    """
    Data loader that continuously samples from replay buffer
    Useful for training world model
    """

    def __init__(self, replay_buffer, batch_size):
        self.replay_buffer = replay_buffer
        self.batch_size = batch_size

    def __iter__(self):
        while True:
            batch = self.replay_buffer.sample(self.batch_size)
            if batch is not None:
                yield batch
            else:
                break

    def sample_batch(self):
        """Sample a single batch"""
        return self.replay_buffer.sample(self.batch_size)