
import time
from multiagent.environment import MultiAgentEnv
import multiagent.scenarios as scenarios
from models.scripted_policy import scripted_action

scenario = scenarios.load("capture_the_flag.py").Scenario()
world = scenario.make_world()

env = MultiAgentEnv(
    world,
    reset_callback=scenario.reset_world,
    reward_callback=scenario.reward,
    observation_callback=scenario.observation,
    done_callback=scenario.done,
    shared_viewer=True,
)

env.shared_reward = False
env.discrete_action_input = True

obs_n = env.reset()

for step in range(200):

    action_n = [
        scripted_action(agent, world)
        for agent in env.agents
    ]

    obs_n, reward_n, done_n, info_n = env.step(action_n)

    if step < 5:
        print(f"\nSTEP {step}")

        for agent, action in zip(env.agents, action_n):
            print(
                agent.name,
                "action:", action,
                "position:", agent.state.p_pos,
                "velocity:", agent.state.p_vel,
                "force:", agent.action.u
            )

    env.render()
    time.sleep(0.05)

    if all(done_n):
        print("Game finished at step", step + 1)
        break

print("Winner:", world.winner)
print("Pickups:", world.pickup_count)
print("Tags:", world.tag_count)

env.close()