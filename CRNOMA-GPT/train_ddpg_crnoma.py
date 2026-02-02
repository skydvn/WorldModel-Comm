from __future__ import annotations

import numpy as np
from ddpg_torch.agent import DDPGAgent, DDPGConfig
from ddpg_torch.noise import OUNoise
from crnoma_env_ddpg import CRNOMAEnvForDDPG, CRNOMAParams

def make_env_two_user():
    return CRNOMAEnvForDDPG(
        CRNOMAParams(
            K=2,
            episode_len=200,
            P_p=1.0,
            P_s_max=1.0,
            noise=1e-3,
            eta=0.7,
            B_max=2.0,
            B_init=1.0,
            R_p_min=0.5,
            qos_penalty=5.0,
            fading="rayleigh",
            time_correlation=0.0,
        ),
        seed=0,
    )


def main():
    env = make_env_two_user()

    # You must set these based on the environment’s observation/action specification.
    state_dim = int(env.state_dim)  # TODO
    action_dim = int(env.action_dim)  # TODO

    # Typical CR-NOMA continuous controls might be:
    #  - alpha in [0,1] (time-sharing coefficient)
    #  - P_s in [0, P_max] (secondary transmit power)
    # So action_low/high reflect that.
    action_low = np.asarray(env.action_low, dtype=np.float32)   # shape (action_dim,)
    action_high = np.asarray(env.action_high, dtype=np.float32) # shape (action_dim,)

    cfg = DDPGConfig(
        gamma=0.99,
        tau=0.005,
        actor_lr=1e-4,
        critic_lr=1e-3,
        batch_size=256,
        warmup_steps=5000,
    )

    agent = DDPGAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        action_low=action_low,
        action_high=action_high,
        cfg=cfg,
        hidden=(256, 256),
        replay_capacity=200000,
        seed=0,
    )

    noise = OUNoise(action_dim, sigma=0.2)

    num_episodes = 500
    max_steps = 200  # per episode
    log_every = 10

    for ep in range(1, num_episodes + 1):
        s = env.reset()
        noise.reset()
        ep_ret = 0.0

        for t in range(max_steps):
            # OU noise is in tanh-space scale (approximately). Small noise is fine.
            a = agent.act(s, noise=noise.sample() * 0.1)
            s2, r, done, info = env.step(a)

            agent.add_transition(s, a, float(r), s2, bool(done))
            stats = agent.train_step()

            ep_ret += float(r)
            s = s2
            if done:
                break

        if ep % log_every == 0:
            msg = f"ep={ep} return={ep_ret:.3f} replay={len(agent.replay)}"
            print(msg)

    agent.save("ddpg_crnoma_torch.pt")
    print("Saved: ddpg_crnoma_torch.pt")


if __name__ == "__main__":
    main()
