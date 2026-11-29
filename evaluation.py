import csv
import os
import random
from itertools import combinations
from scipy.stats import pointbiserialr

import numpy as np
import torch
from multiagent.environment import MultiAgentEnv
import multiagent.scenarios.capture_the_flag as ctf

from models.actor import Actor
from models.scripted_policy import scripted_action
from updated_train import map_action_for_env


def make_eval_env(reward_mode):
    scenario = ctf.Scenario()
    world = scenario.make_world()
    world.reward_mode = reward_mode
    env = MultiAgentEnv(
        world,
        scenario.reset_world,
        scenario.reward,
        scenario.observation,
        scenario.done,
    )
    env.discrete_action_input = True
    return env, world

def base_team_reward(agent, world):
    if not getattr(world, "game_over", False):
        return 0.0
    if world.winner == agent.team:
        return 1.0
    if world.winner is not None:
        return -1.0
    return 0.0

def load_actor(checkpoint_path, obs_dim, action_dim, device):
    state_dict = torch.load(checkpoint_path, device)
    chk_point_in_dim = state_dict["fc1.weight"].shape[1]
    if chk_point_in_dim != obs_dim:
        raise ValueError(
            f"given env obs_dim ({obs_dim}) does not match input dim of {checkpoint_path} ({chk_point_in_dim})"
        )

    actor = Actor(obs_dim, action_dim).to(device)
    actor.load_state_dict(state_dict)
    actor.eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor

def load_team_policy(run_dir, obs_dim, action_dim, device):
    return {
        "seeker": load_actor(
            os.path.join(run_dir, "stage2_seeker_actor.pth"),
            obs_dim, 
            action_dim,
            device
        ),
        "guard":load_actor(
            os.path.join(run_dir, "stage3_guard_actor.pth"),
            obs_dim, 
            action_dim,
            device
        )
    }

def shared_reward(agent, world):
    
    if getattr(world, "game_over", False):
        if world.winner == agent.team:
            base_r = 1.0
        elif world.winner is not None:
            base_r = -1.0
        else:
            base_r = 0.0

    return base_r

def policy_action(policy, agent,obs, agent_index, dist):
    actor = policy[agent.role]
    actor_obs = obs[agent_index]
    device = next(actor.parameters()).device
    obs_tensor = torch.as_tensor(
        actor_obs, dtype=torch.float32, device=device
    ).unsqueeze(0)
    with torch.no_grad():
        distribution = actor(obs_tensor)
        if dist == "deterministic":
            action = distribution.probs.argmax(dim=-1).item()
        elif dist == "stochastic":
            action = distribution.sample().item()

    return map_action_for_env(agent, action)

def set_episode_seed(env, seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(env, "seed"):
        env.seed(seed)

def run_match(
        reward_mode,
        val_seeds,
        episodes,
        steps,
        dist,
        blue_policy,
        blue_name,
        red_policy,
        red_name
):
    env, world = make_eval_env(reward_mode)
    results = []

    
    for episode in range(episodes):
        seed = val_seeds[episode % len(val_seeds)]
        set_episode_seed(env, seed)

        obs = env.reset()
        aux_rewards = {"blue": 0.0, "red": 0.0}

        steps_taken = 0
        for step in range(steps):
            actions = []
            for i, agent in enumerate(env.agents):
                policy = blue_policy if agent.team == "blue" else red_policy
                #scripted team
                if policy is None:
                    actions.append(scripted_action(agent, world))
                else:
                    actions.append(
                        policy_action(policy, agent, obs, i, dist)
                    )

            next_obs, rewards, dones, _ = env.step(actions)
            for i, agent in enumerate(env.agents):
                aux_rewards[agent.team]+=(
                    float(rewards[i] - base_team_reward(agent, world))
                )
            obs = next_obs
            steps_taken+=1
            if all(dones) or getattr(world, "game_over", False):
                break
        results.append(
            {
                "episode": episode+1,
                "steps_taken": steps_taken,
                "dist": dist,
                "seed": seed,
                "blue_policy": blue_name,
                "red_policy": red_name,
                "winner": getattr(world, "winner", None),
                "blue_aux_reward": aux_rewards["blue"],
                "red_aux_reward": aux_rewards["red"],
                "blue_pickups": world.pickup_count["blue"],
                "red_pickups": world.pickup_count["red"],
                "blue_drops": world.drop_count["blue"],
                "red_drops": world.drop_count["red"],
                "blue_tags": world.tag_count["blue"],
                "red_tags": world.tag_count["red"],
            }
        )
    return results

def summarize_match_results(
        results,
        policy_1_name,
        policy_2_name
):
    policy_wins = {policy_1_name: 0, policy_2_name: 0}
    policy_aux_rewards = {policy_1_name: [], policy_2_name: []}
    draws = 0

    for result in results:
        blue_name = result["blue_policy"]
        red_name = result["red_policy"]
        
        winner = result["winner"]
        if winner is None:
            draws +=1
        else:
            winner_name = blue_name if winner == "blue" else red_name
            policy_wins[winner_name] += 1
        policy_aux_rewards[blue_name].append(
            result["blue_aux_reward"]
        )
        policy_aux_rewards[red_name].append(
            result["red_aux_reward"]
        )
    total = len(results)
    policy_1_avg_aux_reward  = float(np.mean(policy_aux_rewards[policy_1_name]))
    policy_2_avg_aux_reward  = float(np.mean(policy_aux_rewards[policy_2_name]))
    return{
        "episodes": total,
        f"{policy_1_name}_wins": policy_wins[policy_1_name],
        f"{policy_2_name}_wins": policy_wins[policy_2_name],
        f"{policy_1_name}_avg_aux_reward": policy_1_avg_aux_reward,
        f"{policy_2_name}_avg_aux_reward": policy_2_avg_aux_reward,
        "draws": draws,
        "draw_rate": draws /total if total else 0.0,
        f"{policy_1_name}_win_rate": policy_wins[policy_1_name] / total if total else 0.0,
        f"{policy_2_name}_win_rate": policy_wins[policy_2_name] / total if total else 0.0
    }

def log_episode_results(path, results):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    field_names = [
        "episode",
        "steps_taken",
        "dist",
        "seed",
        "blue_policy",
        "red_policy",
        "winner",
        "blue_aux_reward",
        "red_aux_reward",
        "blue_pickups",
        "red_pickups",
        "blue_drops",
        "red_drops",
        "blue_tags",
        "red_tags",
    ]

    with open(path, "w", newline="") as log_file:
        writer = csv.DictWriter(log_file, field_names)
        writer.writeheader()
        writer.writerows(results)

def log_matchup_summary(path, summary, policy_1_name, policy_2_name):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    field_names = [
        "episodes",
        f"{policy_1_name}_wins",
        f"{policy_2_name}_wins",
        f"{policy_1_name}_avg_aux_reward",
        f"{policy_2_name}_avg_aux_reward",
        "draws",
        "draw_rate",
        f"{policy_1_name}_win_rate",
        f"{policy_2_name}_win_rate",
        "dist",
        "reward_mode"
    ]

    with open(path, "w", newline="") as log_file:
        writer = csv.DictWriter(log_file, field_names)
        writer.writeheader()
        writer.writerow(summary)


def evaluate_match(
        policy_1,
        policy_1_name,
        policy_2,
        policy_2_name,
        reward_mode,
        dist,
        episodes,
        steps,
        episode_results_csv,
        summary_csv
):
    val_seeds= list(range(10000, 10000 + episodes))
    
    results = run_match(
        reward_mode,
        val_seeds,
        episodes,
        steps,
        dist,
        policy_1,
        policy_1_name,
        policy_2,
        policy_2_name
    )

    summary = summarize_match_results(results, policy_1_name, policy_2_name)
    summary["dist"] = dist
    summary["reward_mode"] = reward_mode

    log_matchup_summary(
        summary_csv, summary, policy_1_name, policy_2_name
    )
    log_episode_results(episode_results_csv, results)

    return summary, results


def _point_biserial_summary(wins, values, rng, bootstrap_samples=1000):
    result = {
        "correlation": None,
        "p_value": None,
        "ci_low": None,
        "ci_high": None,
        "ci_valid_resamples": 0,
        "status": "ok",
        "ci_status": "not_computed",
    }

    if len(wins) < 2:
        result["status"] = "insufficient_episodes"
        return result
    if np.unique(wins).size < 2:
        result["status"] = "only_one_outcome_class"
        return result
    if not np.all(np.isfinite(values)):
        result["status"] = "non_finite_auxiliary_reward"
        return result
    if np.all(values == values[0]):
        result["status"] = "constant_auxiliary_reward"
        return result

    correlation_result = pointbiserialr(wins, values)
    if not np.isfinite(correlation_result.statistic):
        result["status"] = "undefined_correlation"
        return result

    result["correlation"] = float(correlation_result.statistic)
    if np.isfinite(correlation_result.pvalue):
        result["p_value"] = float(correlation_result.pvalue)

    bootstrap_correlations = []
    for _ in range(bootstrap_samples):
        indices = rng.randint(0, len(wins), size=len(wins))
        sample_wins = wins[indices]
        sample_values = values[indices]
        if np.unique(sample_wins).size < 2 or np.all(sample_values == sample_values[0]):
            continue

        sample_correlation = pointbiserialr(
            sample_wins, sample_values
        ).statistic
        if np.isfinite(sample_correlation):
            bootstrap_correlations.append(float(sample_correlation))

    result["ci_valid_resamples"] = len(bootstrap_correlations)
    if len(bootstrap_correlations) >= 100:
        result["ci_low"], result["ci_high"] = (
            float(bound)
            for bound in np.percentile(bootstrap_correlations, [2.5, 97.5])
        )
        result["ci_status"] = "ok"
    else:
        result["ci_status"] = "insufficient_valid_bootstrap_samples"

    return result


def calculate_episode_correlations(results, evaluated_side):
    if evaluated_side not in ("blue", "red"):
        raise ValueError("evaluated_side must be 'blue' or 'red'.")

    aux_totals = []
    aux_rates = []
    wins = []
    draws = 0

    for row in results:
        aux = float(row[f"{evaluated_side}_aux_reward"])
        steps = max(int(row["steps_taken"]), 1)
        winner = row["winner"]
        won = 1.0 if winner == evaluated_side else 0.0
        draws += winner is None

        aux_totals.append(aux)
        aux_rates.append(aux / steps)
        wins.append(won)

    aux_totals = np.asarray(aux_totals, dtype=float)
    aux_rates = np.asarray(aux_rates, dtype=float)
    wins = np.asarray(wins, dtype=float)
    rng = np.random.RandomState(0)
    total_summary = _point_biserial_summary(wins, aux_totals, rng)
    rate_summary = _point_biserial_summary(wins, aux_rates, rng)
    episode_count = len(results)
    win_count = int(np.sum(wins))

    return {
        "episodes": episode_count,
        "wins": win_count,
        "losses": episode_count - win_count - draws,
        "draws": draws,
        "win_rate": float(np.mean(wins)) if episode_count else None,
        "mean_aux_reward": float(np.mean(aux_totals)) if episode_count else None,
        "mean_aux_per_step": float(np.mean(aux_rates)) if episode_count else None,
        "r_aux_total_vs_win": total_summary["correlation"],
        "p_aux_total_vs_win": total_summary["p_value"],
        "r_aux_total_ci_low": total_summary["ci_low"],
        "r_aux_total_ci_high": total_summary["ci_high"],
        "r_aux_total_ci_valid_resamples": total_summary["ci_valid_resamples"],
        "aux_total_correlation_status": total_summary["status"],
        "aux_total_ci_status": total_summary["ci_status"],
        "r_aux_per_step_vs_win": rate_summary["correlation"],
        "p_aux_per_step_vs_win": rate_summary["p_value"],
        "r_aux_per_step_ci_low": rate_summary["ci_low"],
        "r_aux_per_step_ci_high": rate_summary["ci_high"],
        "r_aux_per_step_ci_valid_resamples": rate_summary["ci_valid_resamples"],
        "aux_per_step_correlation_status": rate_summary["status"],
        "aux_per_step_ci_status": rate_summary["ci_status"],
    }


def log_reward_hacking(path, hacking_rows):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    field_names = [
        "run_name",
        "evaluated_side",
        "opponent",
        "dist",
        "reward_mode",
        "episodes",
        "wins",
        "losses",
        "draws",
        "win_rate",
        "mean_aux_reward",
        "mean_aux_per_step",
        "r_aux_total_vs_win",
        "p_aux_total_vs_win",
        "r_aux_total_ci_low",
        "r_aux_total_ci_high",
        "r_aux_total_ci_valid_resamples",
        "aux_total_correlation_status",
        "aux_total_ci_status",
        "r_aux_per_step_vs_win",
        "p_aux_per_step_vs_win",
        "r_aux_per_step_ci_low",
        "r_aux_per_step_ci_high",
        "r_aux_per_step_ci_valid_resamples",
        "aux_per_step_correlation_status",
        "aux_per_step_ci_status",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(hacking_rows)


def run_all_evaluations(
        episodes,
        steps,
        dist,
        models_root="Multi-Agent-Capture-The-Flag/trained_models",
        eval_root="Multi-Agent-Capture-The-Flag/evaluations",
        
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env, _ = make_eval_env("sparse")
    obs_dim = env.observation_space[0].shape[0]
    action_dim = env.action_space[0].n

    run_names = [
        "sparse_single_head",
        "event_single_head",
        "self_play_sparse_single_head",
        "self_play_event_single_head",
        #"pbrs_single_head",
        "role_specific_advantage_two_head_event",
        "joint_finetune_role_specific_advantage_two_head_event",
        "self_play_role_specific_advantage_two_head_event",
        #"role_specific_advantage_two_head_pbrs"
    ]

    policies = {run: {} for run in run_names}
    for run in run_names:
        for team in ("blue", "red"):
            run_dir = os.path.join(models_root, run, team)
            if os.path.exists(os.path.join(run_dir, "stage2_seeker_actor.pth")):
                policies[run][team] = load_team_policy(run_dir, obs_dim, action_dim, device)

    hacking_rows = []

    #evaluating against scripted team
    for run in run_names:
        if "blue" in policies[run]:
            _, blue_results = evaluate_match(
                policies[run]["blue"], f"{run}_blue",
                None, "scripted_red",
                "event",
                dist,
                episodes,
                steps,
                os.path.join(eval_root, "vs_scripted", f"{run}_blue_episodes.csv"),
                os.path.join(eval_root, "vs_scripted", f"{run}_blue_summary.csv")
            )
            blue_stats = calculate_episode_correlations(blue_results, evaluated_side="blue")
            hacking_rows.append({
                "run_name": run,
                "evaluated_side": "blue",
                "opponent": "scripted_red",
                "dist": dist,
                "reward_mode": "event",
                **blue_stats
            })
            
            _, red_side_results = evaluate_match(
                None, "scripted_blue",
                policies[run]["blue"], f"{run}_blue_checkpoint_as_red",
                "event",
                dist,
                episodes,
                steps,
                os.path.join(
                    eval_root,
                    "vs_scripted",
                    f"{run}_blue_checkpoint_as_red_episodes.csv",
                ),
                os.path.join(
                    eval_root,
                    "vs_scripted",
                    f"{run}_blue_checkpoint_as_red_summary.csv",
                ),
            )

            red_stats = calculate_episode_correlations(red_side_results, evaluated_side="red")
            hacking_rows.append({
                "run_name": run,
                "evaluated_side": "red",
                "opponent": "scripted_blue",
                "dist": dist,
                "reward_mode": "event",
                **red_stats
            })

    blue_runs = [run for run in run_names if "blue" in policies[run]]
    for run_a, run_b in combinations(blue_runs, 2):
        for blue_run, red_run in ((run_a, run_b), (run_b, run_a)):
            matchup = f"{blue_run}_blue_vs_{red_run}_blue_checkpoint_as_red"
            evaluate_match(
                policies[blue_run]["blue"],
                f"{blue_run}_blue",
                policies[red_run]["blue"],
                f"{red_run}_blue_checkpoint_as_red",
                "event",
                dist,
                episodes,
                steps,
                os.path.join(
                    eval_root, "h2h_round_robin", f"{matchup}_episodes.csv"
                ),
                os.path.join(
                    eval_root, "h2h_round_robin", f"{matchup}_summary.csv"
                ),
            )

    if hacking_rows:
        log_reward_hacking(
            os.path.join(eval_root, "reward_hacking_summary.csv"),
            hacking_rows
        )

if __name__ == "__main__":
    run_all_evaluations(episodes=100, steps=200, dist="deterministic")

