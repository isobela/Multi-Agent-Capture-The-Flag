import os
import csv
from collections import deque
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
from multiagent.environment import MultiAgentEnv
import multiagent.scenarios.capture_the_flag as capture_the_flag
import time

from networks.actor import Actor
from networks.critic import Single_Head_Critic

from scripted_policy.first_scripted_policy import scripted_action

SCRIPTED_SEEKER_MAX_SPEED = 0.4
SCRIPTED_GUARD_MAX_SPEED = 0.2

SCRIPTED_SEEKER_ACCEL = 1.2
SCRIPTED_GUARD_ACCEL = 0.6

TRAINING_DIAGNOSTIC_COLUMNS = [
    "seeker_episode_return",
    "guard_episode_return",
    "seeker_mean_entropy",
    "guard_mean_entropy",
    "critic_loss",
    "guard_curriculum_progress",
]

#makes training environment
def make_train_env(reward_mode):

    """
    Makes training environment.
    Returns: env (initialized training environment), world (world object from scenario)

    """
    scenario = capture_the_flag.Scenario() #capture the flag scenario
    world = scenario.make_world() #make the capture the flag world
    world.reward_mode = reward_mode #initialize the world's reward mode

    #initialize the multi-agent environment with the world and callbacks from the scenario
    env = MultiAgentEnv(
        world,
        reset_callback=scenario.reset_world,
        reward_callback=scenario.reward,
        observation_callback=scenario.observation,
        done_callback=scenario.done
    )

    env.discrete_action_input = True
    env.shared_reward = False #every agent will not have the same reward, they will have their own individual rewards

    return env, world

def returns_and_advantages(rewards, values, gamma, bootstrap_value=0.0):

    """
    Calculate the returns and advantages for a given set of rewards and values.
    Returns: returns (list of returns), advantages (list of advantages)
    """

    returns = []
    #bootstrap value is the value of the next state, used for bootstrapping the return calculation. 
    # if the episode is not terminated, use the critic's value estimate for the next state as the bootstrap value. 
    # if the episode is terminated, use 0 as the bootstrap value.
    G = float(bootstrap_value) 

    #calculate the returns in reverse order, starting from the last reward and moving backwards.
    #this is done because the return at each time step depends on the return at the next time step.
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)

    #convert the returns and values to tensors, and calculate the advantages as the difference between the returns and the values.
    values = torch.cat(values).reshape(-1)
    returns = torch.as_tensor(
        returns, dtype=values.dtype, device=values.device
    )
    advantages = returns - values.detach()
    
    return returns, advantages

def episode_bootstrap_values(
    critic, obs, episode_terminated, steps_taken, max_steps
):

    """
    Calculate the bootstrap values for the critic at the end of an episode. If the episode is terminated or if the maximum number of steps has not been reached, return zero bootstrap values. Otherwise, use the critic to estimate the value of the next state and return those values.
    Returns: bootstrap_values which is a dictionary seeker" and "guard" as keys and the estimated values for each role as the values
    """

    bootstrap_values = {"seeker": 0.0, "guard": 0.0}
    if episode_terminated or steps_taken < max_steps:
        return bootstrap_values

    device = next(critic.parameters()).device
    global_state = torch.as_tensor(
        np.concatenate(obs), dtype=torch.float32, device=device
    ).unsqueeze(0)
    with torch.no_grad():
        values = critic_values(critic, global_state)
    return {
        role: float(value.reshape(-1)[0].item())
        for role, value in values.items()
    }


def role_step_reward(env, rewards, learning_team, role):

    """
    Calculate the step reward for a specific role in the learning team. The step reward is the sum of the team reward and the auxiliary reward for the specified role. 
    The team reward is +5 if the learning team wins, -5 if the learning team loses, and 0 if the game is not over or if there is a draw. 
    The auxiliary reward is the sum of the individual rewards for all agents in the learning team with the specified role, minus the team reward.
    
    Returns: step_reward which is the step reward for the specified role in the learning team.
    
    """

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


def map_action_for_env(agent, action):
    """
    Mirrors the action for the red team to match the blue team's action space. 
    This is necessary because the red team has a different action space than the blue team, so the actions taken by the red team must be mirrored to stay consistent with those taken by the blue team.

    Returns: action (int) which is the mirrored action for the red team, or the original action for the blue team.
    """
    if agent.team == "red" and action in (1,2):
        return 2 if action == 1 else 1
    return action

def critic_values(critic, global_state):
    """
    Returns: critic values for seeker and guard as a dictionary
    """
    value = critic(global_state)
    return {"seeker": value, "guard": value}


#csv helper functions for logging training metrics
def stage_csv_path(run_dir, stage_num):
    return os.path.join(run_dir, f"metrics_stage{stage_num}.csv")

def log_episode_metrics(writer, episode, steps_taken, world, blue_win_history, red_win_history, draw_history, blue_pickup_history, red_pickup_history, blue_drop_history, red_drop_history, blue_tag_history=None, red_tag_history=None, training_diagnostics=None):
    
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


def episode_training_diagnostics(
    episode_role_rewards,
    episode_entropies,
    agents,
    learning_team,
    critic_loss,
    guard_curriculum_progress=None,
):
    """
    Returns the critic loss, guard curriculum progress, and entropies for the episode in a diagnostics dictionary
    """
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

    """
    Updates critic network
    Returns: critic losses
    """
    critic_losses = []
    bootstrap_values = bootstrap_values or {}
    for role in ("seeker", "guard"):
        rewards = episode_role_rewards[role] #episode rewards for each role
        values = episode_role_values[role] #episode values for each reward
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
        run_dir,
        episodes,
        steps):
    """
    Train the seekers of a team against scripted opponents. The seekers are trained using a policy gradient method, while the guards are controlled by a scripted policy. The function logs the training metrics to a CSV file and returns the trained seeker actor.
    Returns: seeker_actor (a trained seeker actor)
    """

    #initialize the training environment and world
    env, world = make_train_env(reward_mode)

    #initialize the scripted opponents' parameters
    for agent in world.agents:
        if agent.team != learning_team:

            if agent.role == "guard":
                agent.max_speed = SCRIPTED_GUARD_MAX_SPEED 
                agent.accel = SCRIPTED_GUARD_ACCEL

            elif agent.role == "seeker":
                agent.max_speed = SCRIPTED_SEEKER_MAX_SPEED
                agent.accel = SCRIPTED_SEEKER_ACCEL

    obs_dim = env.observation_space[0].shape[0] #dimension of the observation space for each agent
    action_dim = env.action_space[0].n #number of discrete actions available to each agent
    num_agents = len(env.agents) #total number of agents in the environment
    global_state_dim = obs_dim*num_agents #dimension of the concatenated observations of all agents

    #initialize actor and critic networks
    seeker_actor = Actor(obs_dim, action_dim)
    critic = Single_Head_Critic(global_state_dim)

    #initialize optimizers for the actor and critic networks
    seeker_actor_optimizer = optim.Adam(seeker_actor.parameters(), lr=1e-3)
    critic_optimizer = optim.Adam(critic.parameters(), lr=1e-3)

    gamma = 0.99

    #training metrics for csv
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

    #main training loop for the seekers
    for episode in range(episodes):
        obs = env.reset() #reset the environment and get the initial observations for all agents

        episode_log_probs = [[] for _ in range(num_agents)]
        episode_entropies = [[] for _ in range(num_agents)]
        episode_role_rewards = {"seeker": [], "guard": []}
        episode_role_values = {"seeker": [], "guard": []}

        steps_taken = 0
        episode_terminated = False

        for step in range(steps):

            global_state = torch.FloatTensor(np.concatenate(obs)).unsqueeze(0)
            role_vals = critic_values(critic, global_state)
            episode_role_values["seeker"].append(role_vals["seeker"])

            actions = []

            #loop through each agent in the environment and determine their actions based on their team and role. 
            #seekers on the learning team will use the actor network to sample actions. 
            #seekers on the other team will use the scripted policy
            #the other team's guards will use the scripted policy, with a 50% chance of taking a random action to weaken them further.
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

            #take a step in the environment using the selected actions and receive the next observations, rewards, and done flags for all agents.
            next_obs, rewards, dones, _ = env.step(actions)

            #render the episode every 50 episodes to visualize the training process
            if (episode + 1) % 50 == 0:
                env.render(mode="human")
                time.sleep(0.05)

            #calculate the step reward for the seekers in the learning team and append it to the episode_role_rewards dictionary.
            episode_role_rewards["seeker"].append(
                role_step_reward(env, rewards, learning_team, "seeker")
            )

            obs = next_obs
            steps_taken+=1

            #check if the episode is terminated either by all agents being done or if the game is over. 
            if all(dones) or getattr(world, 'game_over', False):
                episode_terminated = True
                break

        #after the episode is completed, calculate the bootstrap values for the critic at the end of the episode. 
        #if the episode is terminated or if the maximum number of steps has not been reached, return zero bootstrap values. 
        #otherwise, use the critic to estimate the value of the next state and return those values.
        bootstrap_values = episode_bootstrap_values(
            critic,
            obs,
            episode_terminated,
            steps_taken,
            steps,
        )

        #calculate the returns and advantages for the seekers in the learning team using the rewards, values, gamma, and bootstrap values.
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
        
        #update the seeker actor network using the calculated policy loss. 
        #if there are any seeker log probabilities, compute the total policy loss, perform backpropagation, and update the network parameters using the optimizer.
        if len(seeker_log_probs) > 0:
            seeker_actor_optimizer.zero_grad()
            seeker_policy_loss = torch.stack(seeker_log_probs).sum()
            seeker_policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(seeker_actor.parameters(), max_norm=0.5)
            seeker_actor_optimizer.step()

        #update the critic network using the calculated returns and advantages.
        #the critic is updated using the episode rewards, values, gamma, and bootstrap values.
        critic_loss = update_critic(
            critic,
            critic_optimizer,
            episode_role_rewards,
            episode_role_values,
            gamma,
            bootstrap_values,
        )

        #get training diagnostics for the episode, including seeker and guard episode returns, mean entropies, critic loss, and guard curriculum progress.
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


#train guards with frozen seekers against scripted opponents
def train_guards(
    reward_mode,
    seeker_actor,
    learning_team,
    run_dir,
    episodes,
    steps,):

    #initialize training environment and world
    env, world = make_train_env(reward_mode)

    #initialize the scripted opponents' parameters
    for agent in world.agents:
        if agent.team != learning_team:
            if agent.role == "guard":
                agent.max_speed = SCRIPTED_GUARD_MAX_SPEED
                agent.accel = SCRIPTED_GUARD_ACCEL

            elif agent.role == "seeker":
                agent.max_speed = SCRIPTED_SEEKER_MAX_SPEED
                agent.accel = SCRIPTED_SEEKER_ACCEL
    
    obs_dim = env.observation_space[0].shape[0] #dimension of the observation space for each agent
    action_dim = env.action_space[0].n #number of discrete actions available to each agent
    num_agents = len(env.agents) #total number of agents in the environment
    global_state_dim = obs_dim*num_agents #dimension of the concatenated observations of all agents

    #freezing seeker actor
    seeker_actor.train()
    for param in seeker_actor.parameters():
        param.requires_grad_(False)

    #initialize guard actor
    guard_actor = Actor(obs_dim, action_dim)

    #initialize critic network
    critic = Single_Head_Critic(global_state_dim)

    #initialize actor and critic learning optimizers
    guard_actor_optimizer = optim.Adam(guard_actor.parameters(), lr=1e-3)    
    critic_optimizer = optim.Adam(critic.parameters(), lr=1e-3)

    gamma = 0.99

    #training metrics for csv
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

    #Main training loop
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
            role_vals = critic_values(critic, global_state)
            episode_role_values["guard"].append(role_vals["guard"])

    
            actions = []

            #loop through each agent in the environment and determine their actions based on their team and role. 
            #guard on the learning team will use the guard actor network to sample actions. 
            #seekers on the learning team will sample from seeker actor to sample actions.
            #seekers and guard on the other team will use a scripted policy
            for i, agent in enumerate(env.agents):
                if agent.team == learning_team and agent.role == "guard":
                    obs_tensor = torch.FloatTensor(obs[i]).unsqueeze(0)
                    dist = guard_actor(obs_tensor)
                    action = dist.sample().item()
                    actions.append(map_action_for_env(agent, action))
    
                    episode_log_probs[i].append(dist.log_prob(torch.tensor([action], dtype=torch.long)).unsqueeze(0))
                    episode_entropies[i].append(dist.entropy().unsqueeze(0))
                elif agent.team == learning_team and agent.role == "seeker":
                    
                    with torch.no_grad():
                        obs_tensor = torch.FloatTensor(obs[i]).unsqueeze(0)
                        dist = seeker_actor(obs_tensor)
                        action = dist.sample().item()
                    actions.append(map_action_for_env(agent, action))
                        
                else:
                    actions.append(scripted_action(agent, world))

            #take a step in the environment using the selected actions and receive the next observations, rewards, and done flags for all agents.
            next_obs, rewards, dones, _ = env.step(actions)

            #calculate the step reward for the seekers in the learning team and append it to the episode_role_rewards dictionary.
            episode_role_rewards["guard"].append(
                role_step_reward(env, rewards, learning_team, "guard")
            )
    
            obs = next_obs
            steps_taken +=1

            #check if the episode is terminated either by all agents being done or if the game is over. 
            if all(dones) or getattr(world, 'game_over', False):
                episode_terminated = True
                break

        #after the episode is completed, calculate the bootstrap values for the critic at the end of the episode. 
        #if the episode is terminated or if the maximum number of steps has not been reached, return zero bootstrap values. 
        #otherwise, use the critic to estimate the value of the next state and return those values.    
        bootstrap_values = episode_bootstrap_values(
            critic,
            obs,
            episode_terminated,
            steps_taken,
            steps,
        )

        #calculate the returns and advantages for the guards in the learning team using the rewards, values, gamma, and bootstrap values.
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

        #update the guard actor network using the calculated policy loss. 
        #if there are any guard log probabilities, compute the total policy loss, perform backpropagation, and update the network parameters using the optimizer.
        if len(guard_log_probs) > 0:
            guard_actor_optimizer.zero_grad()
            guard_policy_loss = torch.stack(guard_log_probs).sum()
            guard_policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(guard_actor.parameters(), max_norm=0.5)
            guard_actor_optimizer.step()

        #update the critic network using the calculated returns and advantages.
        #the critic is updated using the episode rewards, values, gamma, and bootstrap values.    
        critic_loss = update_critic(
            critic,
            critic_optimizer,
            episode_role_rewards,
            episode_role_values,
            gamma,
            bootstrap_values,
        )

        #get training diagnostics for the episode, including seeker and guard episode returns, mean entropies, critic loss, and guard curriculum progress.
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


if __name__ == "__main__":
    run_dir = os.path.join(
        "Results",
        "combined_rerun_one_head"
    )

    os.makedirs(run_dir, exist_ok=True)

    seeker_actor = train_seekers(
        reward_mode="combined",
        learning_team="blue",
        run_dir=run_dir,
        episodes=2000,
        steps=200
    )

    torch.save(
        seeker_actor.state_dict(),
        os.path.join(run_dir, "stage1_seeker_actor.pth")
    )

    guard_actor = train_guards(
        reward_mode="combined",
        seeker_actor=seeker_actor,
        learning_team="blue",
        run_dir=run_dir,
        episodes=2000,
        steps=200
    )

    torch.save(
        guard_actor.state_dict(),
        os.path.join(run_dir, "stage2_guard_actor.pth")
    )