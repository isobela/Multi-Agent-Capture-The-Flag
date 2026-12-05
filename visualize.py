import os
import time
import torch

from updated_train import make_train_env
from models.actor import Actor
from models.first_scripted_policy import scripted_action

run_dir = "Results_Previous_Scripted/combined_one_head"

env, world = make_train_env("old_combined")

# Same opponent difficulty as guard training
for agent in world.agents:
    if agent.team == "red":
        if agent.role == "guard":
            agent.max_speed = 0.2
            agent.accel = 0.6
        else:
            agent.max_speed = 0.4
            agent.accel = 1.2

obs_dim = env.observation_space[0].shape[0]
action_dim = env.action_space[0].n

seeker_actor = Actor(obs_dim, action_dim)
guard_actor = Actor(obs_dim, action_dim)

# Load trained models
seeker_actor.load_state_dict(torch.load(
    os.path.join(run_dir, "stage1_seeker_actor.pth"),
    map_location="cpu"
))

guard_actor.load_state_dict(torch.load(
    os.path.join(run_dir, "stage2_guard_actor.pth"),
    map_location="cpu"
))

seeker_actor.eval()
guard_actor.eval()

# Visualize 5 episodes
for episode in range(5):
    obs = env.reset()

    env.render(mode="human")
    time.sleep(2)

    for step in range(200):
        actions = []

        for i, agent in enumerate(env.agents):
            if agent.team == "blue":
                actor = (
                    seeker_actor if agent.role == "seeker"
                    else guard_actor
                )

                with torch.no_grad():
                    obs_tensor = torch.FloatTensor(
                        obs[i]
                    ).unsqueeze(0)

                    dist = actor(obs_tensor)
                    action = dist.sample().item()

                actions.append(action)

            else:
                actions.append(scripted_action(agent, world))

        obs, rewards, dones, _ = env.step(actions)

        env.render(mode="human")
        time.sleep(0.15)

        if world.game_over:
            break

    print(f"Episode {episode + 1}: Winner = {world.winner}")
    time.sleep(3)

env.close()