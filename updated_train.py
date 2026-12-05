import os
import csv
from collections import deque
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
from multiagent.environment import MultiAgentEnv
import multiagent.scenarios.capture_the_flag as capture_the_flag
import copy
import random
import time

from models.actor import Actor
from models.critic import Two_Head_Critic
from models.critic import Single_Head_Critic

from models.first_scripted_policy import scripted_action

def make_train_env(reward_mode, train_just_seekers=False):
    scenario = capture_the_flag.Scenario()
    world = scenario.make_world()
    world.reward_mode = reward_mode

    if train_just_seekers:
        world.agents = [
            agent for agent in world.agents
            if agent.role == "seeker"
        ]

    env = MultiAgentEnv(
        world,
        reset_callback=scenario.reset_world,
        reward_callback=scenario.reward,
        observation_callback=scenario.observation,
        done_callback=scenario.done
    )

    env.discrete_action_input = True
    env.shared_reward = False

    return env, world

def returns_and_advantages(rewards, values, gamma, bootstrap_value=0.0):
    returns = []
    G = float(bootstrap_value)
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)

    values = torch.cat(values).reshape(-1)
    returns = torch.as_tensor(
        returns, dtype=values.dtype, device=values.device
    )
    advantages = returns - values.detach()
    return returns, advantages

def episode_bootstrap_values(
    critic, obs, use_two_head_critic, episode_terminated, steps_taken, max_steps
):
    bootstrap_values = {"seeker": 0.0, "guard": 0.0}
    if episode_terminated or steps_taken < max_steps:
        return bootstrap_values

    device = next(critic.parameters()).device
    global_state = torch.as_tensor(
        np.concatenate(obs), dtype=torch.float32, device=device
    ).unsqueeze(0)
    with torch.no_grad():
        values = critic_values(critic, global_state, use_two_head_critic)
    return {
        role: float(value.reshape(-1)[0].item())
        for role, value in values.items()
    }

def role_step_reward(env, rewards, learning_team, role):
    role_agents = [
        (i, agent)
        for i, agent in enumerate(env.agents)
        if agent.team == learning_team and agent.role == role
    ]

    if not role_agents:
        return 0.0

    world = env.world

    if not getattr(world, "game_over", False):
        team_reward = 0.0
    elif world.winner == learning_team:
        team_reward = 5.0
    elif world.winner is not None:
        team_reward = -5.0
    else:
        team_reward = 0.0

    auxiliary_reward = sum(
        float(rewards[i]) - team_reward for i, _ in role_agents
    )

    return team_reward + auxiliary_reward

def expand_actor_input(actor, input_dim, feature_mapping):
    old_input_dim = actor.fc1.in_features
    if old_input_dim == input_dim:
        return actor

    expanded_fc1 = nn.Linear(input_dim, actor.fc1.out_features).to(
        device=actor.fc1.weight.device, dtype=actor.fc1.weight.dtype
    )
    with torch.no_grad():
        expanded_fc1.weight.zero_()
        for source_start, target_start, width in feature_mapping:
            expanded_fc1.weight[:, target_start:target_start + width].copy_(
                actor.fc1.weight[:, source_start:source_start + width]
            )
        expanded_fc1.bias.copy_(actor.fc1.bias)

    actor.fc1 = expanded_fc1
    return actor

def map_action_for_env(agent, action):
    if agent.team == "red" and action in (1,2):
        return 2 if action == 1 else 1
    return action

def stage_csv_path(run_dir, stage_num):
    return os.path.join(run_dir, f"metrics_stage{stage_num}.csv")

def make_critic(global_state_dim, use_two_head_critic):
    if use_two_head_critic:
        return Two_Head_Critic(global_state_dim)
    return Single_Head_Critic(global_state_dim)

def critic_values(critic, global_state, use_two_head_critic):
    if use_two_head_critic:
        val_seeker, val_guard = critic(global_state)
        return {"seeker": val_seeker, "guard": val_guard}

    value = critic(global_state)
    return {"seeker": value, "guard": value}

def make_frozen_actor(actor):
    frozen = copy.deepcopy(actor)
    frozen.eval()
    for param in frozen.parameters():
        param.requires_grad_(False)
    return frozen

def make_frozen_team_policy(seeker_actor, guard_actor):
    return {
        "seeker": make_frozen_actor(seeker_actor),
        "guard": make_frozen_actor(guard_actor)
    }

def sample_frozen_action(actor, obs, agent, device):
    obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        dist = actor(obs_tensor)
        action = int(dist.sample().item())
    return map_action_for_env(agent, action)

def log_episode_metrics(writer, episode, steps_taken, world, blue_win_history, red_win_history, draw_history, blue_pickup_history, red_pickup_history, blue_drop_history, red_drop_history, blue_tag_history=None, red_tag_history=None, training_diagnostics=None):
    #record episode stats
    winner = getattr(world, "winner", None)
    
    blue_win_history.append(1.0 if winner == "blue" else 0.0)
    
    blue_pickups = world.pickup_count["blue"]
    blue_pickup_history.append(blue_pickups)
    
    red_win_history.append(1.0 if winner == "red" else 0.0)
    
    red_pickups = world.pickup_count["red"]
    red_pickup_history.append(red_pickups)

    blue_drops = world.drop_count["blue"]
    blue_drop_history.append(blue_drops)

    red_drops = world.drop_count["red"]
    red_drop_history.append(red_drops)
    
    draw_history.append(1.0 if winner is None else 0.0)

    blue_wr = np.mean(blue_win_history)*100
    red_wr = np.mean(red_win_history)*100
    draw_rate = np.mean(draw_history)*100
    
    avg_blue_pickups = np.mean(blue_pickup_history)
    avg_red_pickups = np.mean(red_pickup_history)

    avg_blue_drops = np.mean(blue_drop_history)

    avg_red_drops = np.mean(red_drop_history)
    training_diagnostics = training_diagnostics or {}
    diagnostic_values = [
        training_diagnostics.get(column)
        for column in TRAINING_DIAGNOSTIC_COLUMNS
    ]
    
    if blue_tag_history is not None and red_tag_history is not None:
        blue_tags = world.tag_count["blue"]
        red_tags = world.tag_count["red"]
        
        blue_tag_history.append(blue_tags)
        red_tag_history.append(red_tags)
        
        avg_blue_tags = np.mean(blue_tag_history)
        avg_red_tags = np.mean(red_tag_history)

        writer.writerow([
            episode + 1,
            steps_taken,
            winner,
            blue_wr,
            red_wr,
            draw_rate,
            blue_pickups,
            red_pickups,
            avg_blue_pickups,
            avg_red_pickups,
            blue_drops,
            red_drops,
            avg_blue_drops,
            avg_red_drops,
            blue_tags,
            red_tags,
            avg_blue_tags,
            avg_red_tags,
            *diagnostic_values])

        if(episode+1)%50 == 0:
            print(
                f"Ep {episode+1} | Steps Taken: {steps_taken} | Winning Team: {winner} | Blue Pickups This Ep: {blue_pickups} | "
                f"Red Pickups This Ep: {red_pickups} | Blue Drops This Ep: {blue_drops} | Red Drops This Ep: {red_drops} "
                f"Blue Tags This Ep: {blue_tags} | Red Tags This Ep: {red_tags}"
            )

    else:
        writer.writerow([
            episode + 1,
            steps_taken,
            winner,
            blue_wr,
            red_wr,
            draw_rate,
            blue_pickups,
            red_pickups,
            avg_blue_pickups,
            avg_red_pickups,
            blue_drops,
            red_drops,
            avg_blue_drops,
            avg_red_drops
            ] + diagnostic_values)
        if (episode + 1) % 50 == 0:
            print(
                f"Ep {episode+1} | Steps Taken: {steps_taken} | Winning Team: {winner} | Blue Pickups This Ep: {blue_pickups} "
                f"Red Pickups This Ep: {red_pickups} | Blue Drops This Ep: {blue_drops} | Red Drops This Ep: {red_drops}"
            )


TRAINING_DIAGNOSTIC_COLUMNS = [
    "seeker_episode_return",
    "guard_episode_return",
    "seeker_mean_entropy",
    "guard_mean_entropy",
    "critic_loss",
    "guard_curriculum_progress",
]

def episode_training_diagnostics(
    episode_role_rewards,
    episode_entropies,
    agents,
    learning_team,
    critic_loss,
    guard_curriculum_progress=None,
):
    diagnostics = {
        "critic_loss": critic_loss,
        "guard_curriculum_progress": guard_curriculum_progress,
    }
    for role in ("seeker", "guard"):
        role_rewards = episode_role_rewards[role]
        diagnostics[f"{role}_episode_return"] = (
            float(sum(role_rewards)) if role_rewards else None
        )
        role_entropies = [
            float(entropy.detach().mean().item())
            for index, agent in enumerate(agents)
            if agent.team == learning_team and agent.role == role
            for entropy in episode_entropies[index]
        ]
        diagnostics[f"{role}_mean_entropy"] = (
            float(np.mean(role_entropies)) if role_entropies else None
        )
    return diagnostics

def update_critic(
        critic,
        critic_optimizer,
        episode_role_rewards,
        episode_role_values,
        gamma,
        bootstrap_values=None):
    critic_losses = []
    bootstrap_values = bootstrap_values or {}
    for role in ("seeker", "guard"):
        rewards = episode_role_rewards[role]
        values = episode_role_values[role]
        if not rewards:
            continue

        returns, _ = returns_and_advantages(
            rewards, values, gamma, bootstrap_values.get(role, 0.0)
        )
        predictions = torch.cat(values).reshape(-1)
        critic_losses.append(nn.MSELoss()(predictions, returns))

    if critic_losses:
        critic_loss = torch.stack(critic_losses).sum()
        critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=0.5)
        critic_optimizer.step()
        return float(critic_loss.detach().item())
    return None

#train the seekers of a team against scripted opponents
def train_seekers(
        reward_mode,
        learning_team,
        use_two_head_critic,
        run_dir,
        episodes,
        steps):
    env, world = make_train_env(reward_mode)
    for agent in world.agents:
        if agent.team != learning_team:

            if agent.role == "guard":
                agent.max_speed = 0.2
                agent.accel = 0.6

            elif agent.role == "seeker":
                agent.max_speed = 0.4
                agent.accel = 1.2
    obs_dim = env.observation_space[0].shape[0]
    action_dim = env.action_space[0].n
    num_agents = len(env.agents)
    global_state_dim = obs_dim*num_agents

    seeker_actor = Actor(obs_dim, action_dim)
    critic = make_critic(global_state_dim, use_two_head_critic)

    seeker_actor_optimizer = optim.Adam(seeker_actor.parameters(), lr=1e-3)
    critic_optimizer = optim.Adam(critic.parameters(), lr=1e-3)

    gamma = 0.99

    blue_win_history = deque(maxlen=50)
    red_win_history = deque(maxlen=50)
    draw_history = deque(maxlen=50)
    blue_pickup_history = deque(maxlen=50)
    red_pickup_history = deque(maxlen=50)
    blue_drop_history = deque(maxlen=50)
    red_drop_history = deque(maxlen=50)

    path = stage_csv_path(run_dir, 1)
    log_file = open(path, "w", newline="")
    writer = csv.writer(log_file)

    writer.writerow(
        ["episode",
         "steps_taken",
        "winning_team",
        "blue_win_rate", 
        "red_win_rate",
        "draw_rate",
        "blue_pickups_this_episode",
        "red_pickups_this_episode",
        "avg_blue_pickups",
        "avg_red_pickups",
        "blue_drops_this_episode",
        "red_drops_this_episode",
        "avg_blue_drops",
        "avg_red_drops"] + TRAINING_DIAGNOSTIC_COLUMNS
    )

    for episode in range(episodes):
        obs = env.reset()

        episode_log_probs = [[] for _ in range(num_agents)]
        episode_entropies = [[] for _ in range(num_agents)]
        episode_role_rewards = {"seeker": [], "guard": []}
        episode_role_values = {"seeker": [], "guard": []}

        steps_taken = 0
        episode_terminated = False

        for step in range(steps):

            global_state = torch.FloatTensor(np.concatenate(obs)).unsqueeze(0)
            role_vals = critic_values(critic, global_state, use_two_head_critic)
            episode_role_values["seeker"].append(role_vals["seeker"])

            actions = []
            for i, agent in enumerate(env.agents):
                if agent.team == learning_team and agent.role == "seeker":

                    obs_tensor = torch.FloatTensor(obs[i]).unsqueeze(0)
                    dist = seeker_actor(obs_tensor)
                    action = dist.sample().item()

                    actions.append(map_action_for_env(agent, action))

                    episode_log_probs[i].append(
                        dist.log_prob(
                            torch.tensor([action], dtype=torch.long)
                        ).unsqueeze(0)
                    )

                    episode_entropies[i].append(
                        dist.entropy().unsqueeze(0)
                    )

                # Everyone else: scripted policy
                elif agent.team != learning_team and agent.role == "guard":

                    # Weaken the scripted red guards
                    if np.random.random() < 0.5:
                        actions.append(np.random.randint(0, action_dim))
                    else:
                        actions.append(scripted_action(agent, world))

                else:
                    actions.append(scripted_action(agent, world))

            next_obs, rewards, dones, _ = env.step(actions)
            if (episode + 1) % 50 == 0:
                env.render(mode="human")
                time.sleep(0.05)

            episode_role_rewards["seeker"].append(
                role_step_reward(env, rewards, learning_team, "seeker")
            )

            obs = next_obs
            steps_taken+=1

            if all(dones) or getattr(world, 'game_over', False):
                episode_terminated = True
                break

        bootstrap_values = episode_bootstrap_values(
            critic,
            obs,
            use_two_head_critic,
            episode_terminated,
            steps_taken,
            steps,
        )
        seeker_log_probs = []
        if episode_role_rewards["seeker"]:
            _, advantages = returns_and_advantages(
                episode_role_rewards["seeker"],
                episode_role_values["seeker"],
                gamma,
                bootstrap_values["seeker"],
            )
            for i, agent in enumerate(env.agents):
                if agent.team != learning_team or agent.role != "seeker":
                    continue
                for log_p, entropy, adv in zip(
                    episode_log_probs[i], episode_entropies[i], advantages
                ):
                    policy_loss = -log_p * adv.item() 
                    seeker_log_probs.append(policy_loss)

        if len(seeker_log_probs) > 0:
            seeker_actor_optimizer.zero_grad()
            seeker_policy_loss = torch.stack(seeker_log_probs).sum()
            seeker_policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(seeker_actor.parameters(), max_norm=0.5)
            seeker_actor_optimizer.step()

        critic_loss = update_critic(
            critic,
            critic_optimizer,
            episode_role_rewards,
            episode_role_values,
            gamma,
            bootstrap_values,
        )
        diagnostics = episode_training_diagnostics(
            episode_role_rewards,
            episode_entropies,
            env.agents,
            learning_team,
            critic_loss,
        )
        log_episode_metrics(writer, episode, steps_taken, world, blue_win_history, red_win_history, draw_history, blue_pickup_history, red_pickup_history, blue_drop_history, red_drop_history, training_diagnostics=diagnostics)
        
    log_file.close()
    env.close()    
    return seeker_actor


#train seekers of a team against scripted opponents with static guards
def train_with_static_guards(
        reward_mode,
        seeker_actor,
        learning_team,
        use_two_head_critic,
        run_dir,
        episodes,
        steps
):
    env, world = make_train_env(reward_mode)
    obs_dim = env.observation_space[0].shape[0]
    action_dim = env.action_space[0].n
    num_agents = len(env.agents)
    global_state_dim = obs_dim*num_agents

    seeker_agents = [agent for agent in env.agents if agent.role == "seeker"]
    reference_agent = seeker_agents[0]
    feature_mapping = [(0, 0, 4)]
    source_peer_index = 0
    target_peer_index = 0
    for is_teammate in (True, False):
        source_peers = [
            agent for agent in seeker_agents
            if agent is not reference_agent
            and (agent.team == reference_agent.team) == is_teammate
        ]
        target_peers = [
            agent for agent in env.agents
            if agent is not reference_agent
            and (agent.team == reference_agent.team) == is_teammate
        ]
        target_seeker_indices = [
            peer_index
            for peer_index, peer in enumerate(target_peers)
            if peer.role == "seeker"
        ]
        if len(source_peers) != len(target_seeker_indices):
            raise ValueError("Stage-1 and stage-2 seeker observation layouts do not match.")
        for peer_index in target_seeker_indices:
            feature_mapping.append(
                (4 + 2 * source_peer_index, 4 + 2 * (target_peer_index + peer_index), 2)
            )
            source_peer_index += 1
        target_peer_index += len(target_peers)

    source_suffix_start = 4 + 2 * source_peer_index
    target_suffix_start = 4 + 2 * target_peer_index
    suffix_dim = seeker_actor.fc1.in_features - source_suffix_start
    feature_mapping.append((source_suffix_start, target_suffix_start, suffix_dim))
    seeker_actor = expand_actor_input(
        seeker_actor, obs_dim, feature_mapping
    )

    critic = make_critic(global_state_dim, use_two_head_critic)
    seeker_actor_optimizer = optim.Adam(seeker_actor.parameters(), lr=1e-3)
    critic_optimizer = optim.Adam(critic.parameters(), lr=1e-3)
    gamma = 0.99

    blue_win_history = deque(maxlen=50)
    red_win_history = deque(maxlen=50)
    draw_history = deque(maxlen=50)
    blue_pickup_history = deque(maxlen=50)
    red_pickup_history = deque(maxlen=50)
    blue_drop_history = deque(maxlen=50)
    red_drop_history = deque(maxlen=50)
    blue_tag_history = deque(maxlen=50)
    red_tag_history = deque(maxlen=50)

    path = stage_csv_path(run_dir, 2)
    log_file = open(path, "w", newline="")
    writer = csv.writer(log_file)
    
    writer.writerow(
            ["episode",
            "steps_taken",
            "winning_team",
            "blue_win_rate", 
            "red_win_rate",
            "draw_rate",
            "blue_pickups_this_episode",
            "red_pickups_this_episode",
            "avg_blue_pickups",
            "avg_red_pickups",
            "blue_drops_this_episode",
            "red_drops_this_episode",
            "avg_blue_drops",
            "avg_red_drops",
            "blue_tags_this_episode",
            "red_tags_this_episode",
            "avg_blue_tags",
            "avg_red_tags"] + TRAINING_DIAGNOSTIC_COLUMNS
    )

    for episode in range(episodes):
        obs = env.reset()

        guard_curriculum_progress = episode / max(episodes - 1, 1)
        position_jitter = 0.08 + 0.12 * guard_curriculum_progress
        vertical_scale = 1.0 - guard_curriculum_progress
        for agent_index, agent in enumerate(env.agents):
            if agent.role == "guard":
                spawn_x = world.spawn_zones[agent.team][0]
                target_x = -0.25 if agent.team == "blue" else 0.25
                x_pos = (
                    spawn_x
                    + guard_curriculum_progress * (target_x - spawn_x)
                    + np.random.uniform(-position_jitter, position_jitter)
                )
                y_offset = -0.15 if agent_index % 2 == 0 else 0.15
                y_pos = vertical_scale * (
                    y_offset
                    + np.random.uniform(-0.05, 0.05)
                )
                agent.state.p_pos = np.array([x_pos, y_pos])
        obs = [env._get_obs(agent) for agent in env.agents]
        if reward_mode == "potential":
            scenario = capture_the_flag.Scenario()

            world.current_potentials = {
                agent.name: scenario.potential(agent, world)
                for agent in world.agents
            }

            world.previous_potentials = world.current_potentials.copy()

        episode_log_probs = [[] for _ in range(num_agents)]
        episode_entropies = [[] for _ in range(num_agents)]
        episode_role_rewards = {"seeker": [], "guard": []}
        episode_role_values = {"seeker": [], "guard": []}

        steps_taken = 0
        episode_terminated = False

        for step in range(steps):
            global_state = torch.FloatTensor(np.concatenate(obs)).unsqueeze(0)
            role_vals = critic_values(critic, global_state, use_two_head_critic)
            episode_role_values["seeker"].append(role_vals["seeker"])

            actions = []
            for i, agent in enumerate(env.agents):
                if agent.role == "guard":
                    actions.append(0)
                elif agent.team == learning_team:
                    obs_tensor = torch.FloatTensor(obs[i]).unsqueeze(0)
                    dist = seeker_actor(obs_tensor)
                    action = dist.sample().item()
                    actions.append(map_action_for_env(agent, action))

                    episode_log_probs[i].append(
                        dist.log_prob(torch.tensor([action], dtype=torch.long)).unsqueeze(0)
                    )
                    episode_entropies[i].append(dist.entropy().unsqueeze(0))
                else:
                    actions.append(scripted_action(agent, world))

            next_obs, rewards, dones, _ = env.step(actions)

            episode_role_rewards["seeker"].append(
                role_step_reward(env, rewards, learning_team, "seeker")
            )

            obs = next_obs
            steps_taken+=1
            
            if all(dones) or getattr(world, "game_over", False):
                episode_terminated = True
                break

        bootstrap_values = episode_bootstrap_values(
            critic,
            obs,
            use_two_head_critic,
            episode_terminated,
            steps_taken,
            steps,
        )
        seeker_losses = []
        if episode_role_rewards["seeker"]:
            _, advantages = returns_and_advantages(
                episode_role_rewards["seeker"],
                episode_role_values["seeker"],
                gamma,
                bootstrap_values["seeker"],
            )
        else:
            advantages = []

        for i, agent in enumerate(env.agents):
            if agent.team != learning_team or agent.role != "seeker":
                continue
            for log_prob, entropy, advantage in zip(
                episode_log_probs[i], episode_entropies[i], advantages
            ):
                seeker_losses.append(
                    -log_prob * advantage.item() - 0.01 * entropy
                )

        if seeker_losses:
            seeker_actor_optimizer.zero_grad()
            policy_loss = torch.stack(seeker_losses).sum()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(seeker_actor.parameters(), max_norm=0.5)
            seeker_actor_optimizer.step()

        critic_loss = update_critic(
            critic,
            critic_optimizer,
            episode_role_rewards,
            episode_role_values,
            gamma,
            bootstrap_values,
        )
        diagnostics = episode_training_diagnostics(
            episode_role_rewards,
            episode_entropies,
            env.agents,
            learning_team,
            critic_loss,
            guard_curriculum_progress,
        )
        log_episode_metrics(
            writer,
            episode,
            steps_taken,
            world,
            blue_win_history,
            red_win_history,
            draw_history,
            blue_pickup_history,
            red_pickup_history,
            blue_drop_history,
            red_drop_history,
            blue_tag_history,
            red_tag_history,
            diagnostics,
        )

    log_file.close()
    env.close()
    return seeker_actor, critic

#train guards with frozen seekers against scripted opponents
def train_guards(
    reward_mode,
    seeker_actor,
    learning_team,
    use_two_head_critic,
    run_dir,
    episodes,
    steps,
    critic=None,
    fine_tune_seeker=False,
    initial_guard_actor=None,
    seeker_learning_rate=1e-4):
    if fine_tune_seeker and not use_two_head_critic:
        raise ValueError("Seeker fine-tuning in stage 3 requires a two-head critic.")

    env, world = make_train_env(reward_mode)
    for agent in world.agents:
        if agent.team != learning_team:
            if agent.role == "guard":
                agent.max_speed = 0.2
                agent.accel = 0.6

            elif agent.role == "seeker":
                agent.max_speed = 0.4
                agent.accel = 1.2
    obs_dim = env.observation_space[0].shape[0]
    action_dim = env.action_space[0].n
    num_agents = len(env.agents)
    global_state_dim = obs_dim*num_agents

    seeker_actor.train(fine_tune_seeker)
    for param in seeker_actor.parameters():
        param.requires_grad_(fine_tune_seeker)

    guard_actor = (
        copy.deepcopy(initial_guard_actor)
        if initial_guard_actor is not None
        else Actor(obs_dim, action_dim)
    )
    if critic is None:
        critic = make_critic(global_state_dim, use_two_head_critic)

    guard_actor_optimizer = optim.Adam(guard_actor.parameters(), lr=1e-3)
    seeker_actor_optimizer = (
        optim.Adam(seeker_actor.parameters(), lr=seeker_learning_rate)
        if fine_tune_seeker
        else None
    )
    critic_optimizer = optim.Adam(critic.parameters(), lr=1e-3)

    gamma = 0.99

    blue_win_history = deque(maxlen=50)
    red_win_history = deque(maxlen=50)
    draw_history = deque(maxlen=50)
    blue_pickup_history = deque(maxlen=50)
    red_pickup_history = deque(maxlen=50)
    blue_drop_history = deque(maxlen=50)
    red_drop_history = deque(maxlen=50)
    blue_tag_history = deque(maxlen=50)
    red_tag_history = deque(maxlen=50)

    path = stage_csv_path(run_dir, 3)
    log_file = open(path, "w", newline="")
    writer = csv.writer(log_file)

    writer.writerow(
            ["episode",
            "steps_taken",
            "winning_team",
            "blue_win_rate", 
            "red_win_rate",
            "draw_rate",
            "blue_pickups_this_episode",
            "red_pickups_this_episode",
            "avg_blue_pickups",
            "avg_red_pickups",
            "blue_drops_this_episode",
            "red_drops_this_episode",
            "avg_blue_drops",
            "avg_red_drops",
            "blue_tags_this_episode",
            "red_tags_this_episode",
            "avg_blue_tags",
            "avg_red_tags"] + TRAINING_DIAGNOSTIC_COLUMNS
    )

    for episode in range(episodes):
        obs = env.reset()
    
        episode_log_probs = [[] for _ in range(num_agents)]
        episode_entropies = [[] for _ in range(num_agents)]
        episode_role_rewards = {"seeker": [], "guard": []}
        episode_role_values = {"seeker": [], "guard": []}

        steps_taken = 0
        episode_terminated = False
    
        for step in range(steps):
    
            global_state = torch.FloatTensor(np.concatenate(obs)).unsqueeze(0)
            role_vals = critic_values(critic, global_state, use_two_head_critic)
            episode_role_values["guard"].append(role_vals["guard"])
            if fine_tune_seeker:
                episode_role_values["seeker"].append(role_vals["seeker"])
    
            actions = []
            for i, agent in enumerate(env.agents):
                if agent.team == learning_team and agent.role == "guard":
                    obs_tensor = torch.FloatTensor(obs[i]).unsqueeze(0)
                    dist = guard_actor(obs_tensor)
                    action = dist.sample().item()
                    actions.append(map_action_for_env(agent, action))
    
                    episode_log_probs[i].append(dist.log_prob(torch.tensor([action], dtype=torch.long)).unsqueeze(0))
                    episode_entropies[i].append(dist.entropy().unsqueeze(0))
                elif agent.team == learning_team and agent.role == "seeker":
                    if fine_tune_seeker:
                        obs_tensor = torch.FloatTensor(obs[i]).unsqueeze(0)
                        dist = seeker_actor(obs_tensor)
                        action = dist.sample().item()
                        episode_log_probs[i].append(
                            dist.log_prob(
                                torch.tensor([action], dtype=torch.long)
                            ).unsqueeze(0)
                        )
                        episode_entropies[i].append(dist.entropy().unsqueeze(0))
                    else:
                        with torch.no_grad():
                            obs_tensor = torch.FloatTensor(obs[i]).unsqueeze(0)
                            dist = seeker_actor(obs_tensor)
                            action = dist.sample().item()
                    actions.append(map_action_for_env(agent, action))
                else:
                    actions.append(scripted_action(agent, world))
    
            next_obs, rewards, dones, _ = env.step(actions)

            episode_role_rewards["guard"].append(
                role_step_reward(env, rewards, learning_team, "guard")
            )
            if fine_tune_seeker:
                episode_role_rewards["seeker"].append(
                    role_step_reward(env, rewards, learning_team, "seeker")
                )
    
            obs = next_obs
            steps_taken +=1
    
            if all(dones) or getattr(world, 'game_over', False):
                episode_terminated = True
                break
    
        bootstrap_values = episode_bootstrap_values(
            critic,
            obs,
            use_two_head_critic,
            episode_terminated,
            steps_taken,
            steps,
        )
        guard_log_probs = []
        if episode_role_rewards["guard"]:
            _, advantages = returns_and_advantages(
                episode_role_rewards["guard"],
                episode_role_values["guard"],
                gamma,
                bootstrap_values["guard"],
            )
        else:
            advantages = []

        for i, agent in enumerate(env.agents):
            if agent.team != learning_team or agent.role != "guard":
                continue
            for log_p, entropy, adv in zip(episode_log_probs[i], episode_entropies[i], advantages):
                policy_loss = -log_p * adv.item() - 0.01*entropy
                guard_log_probs.append(policy_loss)
    
        if len(guard_log_probs) > 0:
            guard_actor_optimizer.zero_grad()
            guard_policy_loss = torch.stack(guard_log_probs).sum()
            guard_policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(guard_actor.parameters(), max_norm=0.5)
            guard_actor_optimizer.step()

        if fine_tune_seeker and episode_role_rewards["seeker"]:
            _, seeker_advantages = returns_and_advantages(
                episode_role_rewards["seeker"],
                episode_role_values["seeker"],
                gamma,
                bootstrap_values["seeker"],
            )
            seeker_log_probs = []
            for i, agent in enumerate(env.agents):
                if agent.team != learning_team or agent.role != "seeker":
                    continue
                for log_prob, entropy, advantage in zip(
                    episode_log_probs[i],
                    episode_entropies[i],
                    seeker_advantages,
                ):
                    seeker_log_probs.append(
                        -log_prob * advantage.item() - 0.01 * entropy
                    )

            if seeker_log_probs:
                seeker_actor_optimizer.zero_grad()
                seeker_policy_loss = torch.stack(seeker_log_probs).sum()
                seeker_policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    seeker_actor.parameters(), max_norm=0.5
                )
                seeker_actor_optimizer.step()
    
        critic_loss = update_critic(
            critic,
            critic_optimizer,
            episode_role_rewards,
            episode_role_values,
            gamma,
            bootstrap_values,
        )
        diagnostics = episode_training_diagnostics(
            episode_role_rewards,
            episode_entropies,
            env.agents,
            learning_team,
            critic_loss,
        )
        log_episode_metrics(writer, episode, steps_taken, world, blue_win_history, red_win_history, draw_history, blue_pickup_history, red_pickup_history, blue_drop_history, red_drop_history, blue_tag_history, red_tag_history, diagnostics)

    log_file.close()
    env.close()

    for param in seeker_actor.parameters():
        param.requires_grad_(True)
    seeker_actor.train()

    return guard_actor

#self play with frozen policies
def train_self_play(
        reward_mode,
        seeker_actor,
        guard_actor,
        use_two_head_critic,
        run_dir,
        episodes,
        steps,
        learning_team,
        refresh_every=100,
        max_pool_size=5
):
    if refresh_every <= 0:
        raise ValueError("refresh_every must be greater than zero.")
    if max_pool_size <= 0:
        raise ValueError("max_pool_size must be greater than zero.")
    if learning_team not in ("blue", "red"):
        raise ValueError("learning_team must be 'blue' or 'red'.")

    seeker_actor = copy.deepcopy(seeker_actor)
    guard_actor = copy.deepcopy(guard_actor)
    device = next(seeker_actor.parameters()).device
    env, world = make_train_env(reward_mode)
    num_agents = len(env.agents)
    global_state_dim = sum(
        observation_space.shape[0] for observation_space in env.observation_space
    )
    critic = make_critic(global_state_dim, use_two_head_critic).to(device)

    seeker_actor.train()
    guard_actor.train()
    for param in seeker_actor.parameters():
        param.requires_grad_(True)
    for param in guard_actor.parameters():
        param.requires_grad_(True)

    seeker_optimizer = optim.Adam(seeker_actor.parameters(), lr=1e-3)
    guard_optimizer = optim.Adam(guard_actor.parameters(), lr=1e-3)
    critic_optimizer = optim.Adam(critic.parameters(), lr=1e-3)

    snapshot_pool = [make_frozen_team_policy(seeker_actor, guard_actor)]
    gamma = 0.99
    
    blue_win_history = deque(maxlen=50)
    red_win_history = deque(maxlen=50)
    draw_history = deque(maxlen=50)
    blue_pickup_history = deque(maxlen=50)
    red_pickup_history = deque(maxlen=50)
    blue_drop_history = deque(maxlen=50)
    red_drop_history = deque(maxlen=50)
    blue_tag_history = deque(maxlen=50)
    red_tag_history = deque(maxlen=50)
    
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "self_play_metrics.csv")
    log_file = open(path, "w", newline="")
    writer = csv.writer(log_file)
    writer.writerow([
        "episode",
        "steps_taken",
        "winning_team",
        "blue_win_rate",
        "red_win_rate",
        "draw_rate",
        "blue_pickups_this_episode",
        "red_pickups_this_episode",
        "avg_blue_pickups",
        "avg_red_pickups",
        "blue_drops_this_episode",
        "red_drops_this_episode",
        "avg_blue_drops",
        "avg_red_drops",
        "blue_tags_this_episode",
        "red_tags_this_episode",
        "avg_blue_tags",
        "avg_red_tags",
    ] + TRAINING_DIAGNOSTIC_COLUMNS)

    for episode in range(episodes):
        if episode > 0 and episode % refresh_every == 0:
            snapshot_pool.append(make_frozen_team_policy(seeker_actor, guard_actor))
            if len(snapshot_pool) > max_pool_size:
                snapshot_pool.pop(0)

        opp_snapshot = random.choice(snapshot_pool)
        obs = env.reset()

        episode_log_probs = [[] for _ in range(num_agents)]
        episode_entropies = [[] for _ in range(num_agents)]
        episode_role_rewards = {"seeker": [], "guard": []}
        episode_role_values = {"seeker": [], "guard": []}

        steps_taken = 0
        episode_terminated = False

        for step in range(steps):
            global_state = torch.as_tensor(
                np.concatenate(obs), dtype=torch.float32, device=device
            ).unsqueeze(0)
            role_vals = critic_values(critic, global_state, use_two_head_critic)
            episode_role_values["seeker"].append(role_vals["seeker"])
            episode_role_values["guard"].append(role_vals["guard"])

            actions = []

            for i, agent in enumerate(env.agents):
                if agent.team == learning_team:
                    actor = seeker_actor if agent.role == "seeker" else guard_actor
                    obs_tensor = torch.FloatTensor(obs[i]).unsqueeze(0)
                    dist = actor(obs_tensor)
                    action = int(dist.sample().item())
                    actions.append(map_action_for_env(agent, action))

                    episode_log_probs[i].append(
                        dist.log_prob(torch.tensor([action], dtype=torch.long, device=device))
                    )
                    episode_entropies[i].append(dist.entropy().unsqueeze(0))
                else:
                    opp_actor = opp_snapshot[agent.role]
                    actions.append(sample_frozen_action(opp_actor, obs[i], agent, device))

            next_obs, rewards, dones, _ = env.step(actions)

            episode_role_rewards["seeker"].append(
                role_step_reward(env, rewards, learning_team, "seeker")
            )
            episode_role_rewards["guard"].append(
                role_step_reward(env, rewards, learning_team, "guard")
            )

            obs = next_obs
            steps_taken+=1
            if all(dones) or getattr(world, "game_over", False):
                episode_terminated = True
                break

        bootstrap_values = episode_bootstrap_values(
            critic,
            obs,
            use_two_head_critic,
            episode_terminated,
            steps_taken,
            steps,
        )
        for role, actor, optimizer in (
            ("seeker", seeker_actor, seeker_optimizer),
            ("guard", guard_actor, guard_optimizer),
        ):
            if not episode_role_rewards[role]:
                continue

            _, advantages = returns_and_advantages(
                episode_role_rewards[role],
                episode_role_values[role],
                gamma,
                bootstrap_values[role],
            )
            role_losses = []
            for i, agent in enumerate(env.agents):
                if agent.team != learning_team or agent.role != role:
                    continue
                for log_prob, entropy, advantage in zip(
                    episode_log_probs[i], episode_entropies[i], advantages
                ):
                    role_losses.append(
                        -log_prob * advantage.item() - 0.01 * entropy
                    )

            if role_losses:
                optimizer.zero_grad()
                loss = torch.stack(role_losses).sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=0.5)
                optimizer.step()

        critic_loss = update_critic(
            critic,
            critic_optimizer,
            episode_role_rewards,
            episode_role_values,
            gamma,
            bootstrap_values,
        )

        diagnostics = episode_training_diagnostics(
            episode_role_rewards,
            episode_entropies,
            env.agents,
            learning_team,
            critic_loss,
        )
        log_episode_metrics(
            writer,
            episode,
            steps_taken,
            world,
            blue_win_history,
            red_win_history,
            draw_history,
            blue_pickup_history,
            red_pickup_history,
            blue_drop_history,
            red_drop_history,
            blue_tag_history,
            red_tag_history,
            diagnostics,
        )

    log_file.close()
    env.close()

    torch.save(
        seeker_actor.state_dict(),
        os.path.join(run_dir, "stage2_seeker_actor.pth"),
    )
    torch.save(
        guard_actor.state_dict(),
        os.path.join(run_dir, "stage3_guard_actor.pth"),
    )

    return seeker_actor, guard_actor

def run_team_curriculum(
        reward_mode,
        learning_team,
        use_two_head_critic,
        run_name,
        episodes,
        steps
):

    run_dir = os.path.join(
        "Multi-Agent-Capture-The-Flag/trained_models", run_name, learning_team
    )
    os.makedirs(run_dir, exist_ok=True)

    seeker_actor = train_seekers(
        reward_mode,
        learning_team,
        use_two_head_critic,
        run_dir,
        episodes,
        steps
    )

    torch.save(
        seeker_actor.state_dict(), os.path.join(run_dir, "stage1_seeker_actor.pth")
    )

    seeker_actor, critic = train_with_static_guards(
        reward_mode,
        seeker_actor,
        learning_team,
        use_two_head_critic,
        run_dir,
        episodes,
        steps
    )

    torch.save(
        seeker_actor.state_dict(), os.path.join(run_dir, "stage2_seeker_actor.pth")
    )

    guard_actor = train_guards(
        reward_mode,
        seeker_actor,
        learning_team,
        use_two_head_critic,
        run_dir,
        episodes,
        steps,
        critic=critic if use_two_head_critic else None,
    )

    torch.save(
        guard_actor.state_dict(), os.path.join(run_dir, "stage3_guard_actor.pth")
    )

    return seeker_actor, guard_actor

def train(
        episodes,
        steps,
        teams=["blue"],
        self_play_episodes=None,
        self_play_refresh_every=100,
        self_play_max_pool_size=5,
        joint_finetune_episodes=None,
        seeker_finetune_learning_rate=1e-4,
):
    os.makedirs("Multi-Agent-Capture-The-Flag/trained_models", exist_ok=True)
    models = {}
    if self_play_episodes is None:
        self_play_episodes = episodes
    if joint_finetune_episodes is None:
        joint_finetune_episodes = episodes

    for team in teams:
        team_models = {}

        #team with shared team reward + single-head critic
        team_models["sparse"] = run_team_curriculum(
            "sparse",
            team,
            False,
            "sparse_single_head",
            episodes,
            steps,
        )

        #team with individual event bonuses/penalties + single-head critic
        team_models["event"] = run_team_curriculum(
            "event",
            team,
            False,
            "event_single_head",
            episodes,
            steps,
        )

        # Potential-based shaping + single-head critic
        team_models["pbrs"] = run_team_curriculum(
            "potential",
            team,
            False,
            "pbrs_single_head",
            episodes,
            steps,
        )

        #team with role-specific advantage estimation + two-head critic
        #currently trained with event bonuses
        #once pbrs is implemented we could also train a team with that + two head critic
        team_models["role-specific-advantage-event"] = run_team_curriculum(
            "event",
            team,
            True,
            "role_specific_advantage_two_head_event",
            episodes,
            steps,
        )

        # Potential-based shaping + two-head critic
        team_models["role-specific-advantage-pbrs"] = run_team_curriculum(
            "potential",
            team,
            True,
            "role_specific_advantage_two_head_pbrs",
            episodes,
            steps,
)
        
        models[team] = team_models

    if "blue" in models:
        seeker_actor, guard_actor = models["blue"][
            "role-specific-advantage-event"
        ]
        seeker_actor = copy.deepcopy(seeker_actor)
        guard_actor = copy.deepcopy(guard_actor)
        joint_finetune_run_dir = os.path.join(
            "Multi-Agent-Capture-The-Flag",
            "trained_models",
            "joint_finetune_role_specific_advantage_two_head_event",
            "blue",
        )
        os.makedirs(joint_finetune_run_dir, exist_ok=True)
        env, _ = make_train_env("event")
        global_state_dim = (
            env.observation_space[0].shape[0] * len(env.agents)
        )
        joint_finetune_critic = make_critic(
            global_state_dim, use_two_head_critic=True
        )
        guard_actor = train_guards(
            reward_mode="event",
            seeker_actor=seeker_actor,
            learning_team="blue",
            use_two_head_critic=True,
            run_dir=joint_finetune_run_dir,
            episodes=joint_finetune_episodes,
            steps=steps,
            critic=joint_finetune_critic,
            fine_tune_seeker=True,
            initial_guard_actor=guard_actor,
            seeker_learning_rate=seeker_finetune_learning_rate,
        )
        torch.save(
            seeker_actor.state_dict(),
            os.path.join(joint_finetune_run_dir, "stage2_seeker_actor.pth"),
        )
        torch.save(
            guard_actor.state_dict(),
            os.path.join(joint_finetune_run_dir, "stage3_guard_actor.pth"),
        )
        models["blue"][
            "joint-finetune-role-specific-advantage-event"
        ] = (seeker_actor, guard_actor)

        self_play_configs = (
            (
                "sparse",
                "sparse",
                False,
                "self_play_sparse_single_head",
                "self-play-sparse",
            ),
            (
                "event",
                "event",
                False,
                "self_play_event_single_head",
                "self-play-event",
            ),
            (
                "role-specific-advantage-event",
                "event",
                True,
                "self_play_role_specific_advantage_two_head_event",
                "self-play-role-specific-advantage-event",
            ),
            (
                "pbrs",
                "potential",
                False,
                "self_play_pbrs_single_head",
                "self-play-pbrs",
            ),
            (
                "role-specific-advantage-pbrs",
                "potential",
                True,
                "self_play_role_specific_advantage_two_head_pbrs",
                "self-play-role-specific-advantage-pbrs",
            ),
        )
        for baseline_key, reward_mode, use_two_head_critic, run_name, model_key in self_play_configs:
            seeker_actor, guard_actor = models["blue"][baseline_key]
            self_play_run_dir = os.path.join(
                "Multi-Agent-Capture-The-Flag",
                "trained_models",
                run_name,
                "blue",
            )
            models["blue"][model_key] = train_self_play(
                reward_mode=reward_mode,
                seeker_actor=seeker_actor,
                guard_actor=guard_actor,
                use_two_head_critic=use_two_head_critic,
                run_dir=self_play_run_dir,
                episodes=self_play_episodes,
                steps=steps,
                learning_team="blue",
                refresh_every=self_play_refresh_every,
                max_pool_size=self_play_max_pool_size,
            )

    return models

#potential evaluation plan
#evaluate each reward strcture against scripted fixed opponents
#evaluate head-to-head between a team trained with role-specific rewards (event, pbrs) and a team trained with shared reward
#evaluate head-to-head between a team trained with role-specific rewards (event, pbrs) with one critic head, and a team trained with role-specific advantage estimation 

#evaluation metric for reward hacking
    #plain-event bonuses next to their potential-based version
    #measurable sign of hacking is auxiliary reward collected per game against win rate

if __name__ == "__main__":
    run_dir = os.path.join(
        "Results_Previous_Scripted",
        "combined_new_one_head"
    )

    os.makedirs(run_dir, exist_ok=True)

    seeker_actor = train_seekers(
        reward_mode="combined",
        learning_team="blue",
        use_two_head_critic=False,
        run_dir=run_dir,
        episodes=2000,
        steps=200
    )

    torch.save(
        seeker_actor.state_dict(),
        os.path.join(run_dir, "stage1_seeker_actor.pth")
    )

    guard_actor = train_guards(
        reward_mode="old_combined",
        seeker_actor=seeker_actor,
        learning_team="blue",
        use_two_head_critic=False,
        run_dir=run_dir,
        episodes=2000,
        steps=200
    )

    torch.save(
        guard_actor.state_dict(),
        os.path.join(run_dir, "stage2_guard_actor.pth")
    )