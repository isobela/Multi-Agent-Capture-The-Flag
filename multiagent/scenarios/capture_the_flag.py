from multiagent.core import World, Agent, Landmark
from multiagent.scenario import BaseScenario
import numpy as np

class Scenario(BaseScenario):
    def make_world(self):
        world = World()
        world.dim_c = 2 # no communication

        num_blue_agents = 4
        num_red_agents = 4
        num_agents = num_blue_agents + num_red_agents
        num_landmarks = 2 # 2 flags

        world.agents = [Agent() for i in range(num_agents)]

        for i, agent in enumerate(world.agents):
            agent.team = "blue" if i < 4 else "red" # team blue (i=0,1,3,4), team red (i=4,5,6,7)
            agent.role = "seeker" if i % 4 < 2 else "guard" # i = 0,1,4,5 are seekers & i = 2,3,6,7 are guards
            agent.name = f"{agent.team} {agent.role} {i}"

            agent.collide = False
            agent.silent = True
            agent.size = 0.05
            agent.accel = 3.0
            agent.max_speed = 1.0
            agent.hasFlag = False

            agent.step_pickup = 0
            agent.step_tag = 0
            agent.step_tagged = 0
            agent.step_dropped_flag = 0


            agent.color = (
                np.array([0.2, 0.4, 0.9]) if agent.team == "blue"
                else np.array([0.9, 0.2, 0.2]))
            
        world.landmarks = [Landmark() for _ in range(2)]

        for i, flag in enumerate(world.landmarks):
            flag.team = "blue" if i == 0 else "red"
            flag.name = f"{flag.team}_flag"

            flag.collide = False
            flag.movable = False # keep false, controlled manually
            flag.size = 0.07
            flag.boundary = False

            flag.carrier = None

        world.spawn_zones = {
            "blue": np.array([-0.7, 0.0]),
            "red": np.array([0.7, 0.0])
        }
        
        world.game_update_callback = self.update_game
        self.reset_world(world)
        return world
    

    def reset_world(self, world):
        world.winner = None
        world.game_over = False
        world.flag_carrier = None
        world.pickup_count = {"blue": 0, "red": 0}
        world.tag_count = {"blue": 0, "red": 0}
        world.drop_count = {"blue": 0, "red": 0}

        world.step_count = 0
        world.max_steps = 200

        # Initialize flags
        for flag in world.landmarks:
            if flag.team == "blue":
                flag.state.p_pos = np.array([-0.4, 0.0])
                flag.color = np.array([0.2, 0.4, 0.9])
            else:
                flag.state.p_pos = np.array([0.4, 0.0])
                flag.color = np.array([0.9, 0.2, 0.2])

            flag.state.p_vel = np.zeros(world.dim_p)
            flag.carrier = None

        # Spawn agents around their team's spawn zone
        for idx, agent in enumerate(world.agents):

            center = world.spawn_zones[agent.team]

            #give each teammate a distinct vertical offset to avoid spawning on top of each other
            y_offset = -0.15 if (idx % 2 == 0) else 0.15
            # Random offset around spawn center
            offset = np.array([np.random.uniform(-0.08, 0.08), y_offset + np.random.uniform(-0.05, 0.05)])

            agent.state.p_pos = center + offset
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)
            agent.hasFlag = False
            agent.step_pickup = 0
            agent.step_tag = 0
            agent.step_tagged = 0
            agent.step_dropped_flag = 0

            # Set colors
            if agent.team == "blue":
                agent.color = np.array([0.2, 0.4, 0.9])
            else:
                agent.color = np.array([0.9, 0.2, 0.2])

        world.previous_potentials = {
        agent.name: self.potential(agent, world)
        for agent in world.agents}

        world.current_potentials = world.previous_potentials.copy()

    def seeker_potential(self, agent, world):

        home = world.spawn_zones[agent.team]

        if agent.hasFlag:
            return -np.linalg.norm(agent.state.p_pos - home)

        enemy_flag = next(
            flag for flag in world.landmarks
            if flag.team != agent.team
        )

        flag_pos = enemy_flag.state.p_pos

        return -(
            np.linalg.norm(agent.state.p_pos - flag_pos)
            + np.linalg.norm(flag_pos - home)
        )
    
    def old_seeker_potential(self, agent, world):
        if agent.hasFlag:
            target = world.spawn_zones[agent.team]

        else:
            enemy_flag = next(
                flag for flag in world.landmarks
                if flag.team != agent.team
            )

            target = enemy_flag.state.p_pos

        distance = np.linalg.norm(agent.state.p_pos - target)

        return -distance
    
    def guard_potential(self, agent, world):
        own_flag = next(
            flag for flag in world.landmarks
            if flag.team == agent.team
        )

        flag_dist = self.distance(agent, own_flag)

        invaders = [
            other for other in world.agents
            if other.team != agent.team
            and other.role == "seeker"
            and self.on_territory(other, agent.team)
        ]

        if invaders:
            invader_dist = min(
                self.distance(agent, other)
                for other in invaders
            )

            return -0.3 * flag_dist - 0.7 * invader_dist

        return -0.3 * flag_dist
    
    def potential(self, agent, world):
        if world.game_over:
            return 0.0
        if agent.role == "seeker":
            return self.seeker_potential(agent, world)

        return self.guard_potential(agent, world)

    def reward(self, agent, world):

        # shared team reward
        base_r = 0.0

        if world.game_over:
            if world.winner == agent.team:
                base_r = 5.0
            elif world.winner is not None:
                base_r = -5.0

        reward_mode = getattr(world, "reward_mode", "sparse")

        # A: Sparse baseline
        if reward_mode == "sparse":
            return base_r

        # B: Individual event bonuses 
        elif reward_mode == "event":

            event_r = 0.0

            # event rewards
            event_r += 0.1 * agent.step_pickup
            event_r += 0.1 * agent.step_tag
            event_r -= 0.05 * agent.step_tagged
            event_r -= 0.05 * agent.step_dropped_flag

            return base_r + event_r 
        
        # old heuristic
        elif reward_mode == "old_heuristic":
            if agent.role == "seeker":
                return base_r + 0.1 * self.old_seeker_potential(agent, world)
            return base_r

        # C. Heuristic rewards for seekers
        elif reward_mode == "heuristic":
            if agent.role != "seeker":
                return base_r
            
            # only using heuristics for seekers.
            home = world.spawn_zones[agent.team]
            enemy_flag = next(
                flag for flag in world.landmarks
                if flag.team != agent.team
            )

            # reward seeker based on current objective
            if agent.hasFlag:
                distance = np.linalg.norm(agent.state.p_pos - home)
                navigation_r = 0.3 * (1.0 - distance)
            else:
                distance = self.distance(agent, enemy_flag)
                navigation_r = -0.1 * distance

            # discourage getting close to enemy guards
            avoidance_r = 0.0
            for guard in world.agents:
                if guard.role == "guard" and guard.team != agent.team:
                    if self.on_territory(agent, guard.team):
                        guard_dist = self.distance(agent, guard)

                        if guard_dist < 0.25:
                            avoidance_r -= 0.2 * (1.0 - guard_dist / 0.25)

            return (base_r + navigation_r + avoidance_r)
        
        elif reward_mode == "old_combined":

            # Individual event-based rewards
            event_r = 0.0

            event_r += 0.1 * agent.step_pickup
            event_r += 0.1 * agent.step_tag
            event_r -= 0.05 * agent.step_tagged
            event_r -= 0.05 * agent.step_dropped_flag

            # Individual distance-based heuristic
            heuristic_r = 0.0

            if agent.role == "seeker":
                heuristic_r = 0.1 * self.old_seeker_potential(agent, world)

            return base_r + event_r + heuristic_r

                
        # D. Combined reward: event + extended heuristic
        elif reward_mode == "combined":

            # Individual event rewards (unchanged)
            event_r = 0.0
            event_r += 0.1 * agent.step_pickup
            event_r += 0.1 * agent.step_tag
            event_r -= 0.05 * agent.step_tagged
            event_r -= 0.05 * agent.step_dropped_flag

            heuristic_r = 0.0
            avoidance_r = 0.0

            if agent.role == "seeker":

                # Original navigation heuristic (unchanged)
                heuristic_r = 0.1 * self.old_seeker_potential(agent, world)

                # NEW: Guard avoidance penalty
                for guard in world.agents:
                    if guard.role == "guard" and guard.team != agent.team:
                        if self.on_territory(agent, guard.team):
                            guard_dist = self.distance(agent, guard)

                            if guard_dist < 0.25:
                                avoidance_r -= 0.2 * (1.0 - guard_dist / 0.25)

            return base_r + event_r + heuristic_r + avoidance_r

        raise ValueError(f"Unknown reward mode: {reward_mode}")
            
        


    def observation(self, agent, world):

        #mirror x-axis for red team so both teams see own base on the left (-x)
        sign = -1.0 if agent.team == "red" else 1.0

        def rel_vec(target_pos):
            vec = target_pos - agent.state.p_pos
            return np.array([sign*vec[0], vec[1]])

        own_pos = np.array([sign*agent.state.p_pos[0], agent.state.p_pos[1]])
        own_vel = np.array([sign*agent.state.p_vel[0], agent.state.p_vel[1]])

        teammates = [rel_vec(o.state.p_pos) for o in world.agents if o is not agent and o.team == agent.team]
        opponents = [rel_vec(o.state.p_pos) for o in world.agents if o.team != agent.team]

        own_flag = [rel_vec(f.state.p_pos) for f in world.landmarks if f.team == agent.team]
        enemy_flag = [rel_vec(f.state.p_pos) for f in world.landmarks if f.team != agent.team]
        
        own_home = [rel_vec(world.spawn_zones[agent.team])]

        # Whether this agent is carrying a flag
        has_flag = np.array([float(agent.hasFlag)])

            # Role: seeker = 1, guard = 0
        role = np.array([float(agent.role == "seeker")])

        return np.concatenate(
            [own_pos, own_vel]
            + teammates
            + opponents
            + own_flag
            + enemy_flag
            + own_home
            + [has_flag, role]
        )
    
    def distance(self, entity1, entity2):
        return np.linalg.norm(
            entity1.state.p_pos - entity2.state.p_pos
        )

    def on_territory(self, agent, team):
        x = agent.state.p_pos[0]

        if team == "blue":
            return x < 0
        else:
            return x >= 0

    def respawn(self, agent, world):
        center = world.spawn_zones[agent.team]

        agent.state.p_pos = center + np.random.uniform(
            -0.15, 0.15, size=2
        )
        agent.state.p_vel = np.zeros(world.dim_p)

    def guard_territory(self, guard):
        #enforce guards to stay on their team's sides
        if guard.team == "blue":
            if guard.state.p_pos[0] > 0.0:
                guard.state.p_pos[0] = 0.0
                if guard.state.p_vel[0] > 0.0:
                    guard.state.p_vel[0] = 0.0

        else:
            if guard.state.p_pos[0] < 0.0:
                guard.state.p_pos[0] = 0.0
                if guard.state.p_vel[0] < 0.0:
                    guard.state.p_vel[0] = 0.0    

    def update_game(self, world):
        if world.game_over:
            return
        
        world.step_count += 1
        # Reset individual event counters
        for agent in world.agents:
            agent.step_pickup = 0
            agent.step_tag = 0
            agent.step_tagged = 0
            agent.step_dropped_flag = 0

        # Store potentials from the previous completed state
        world.previous_potentials = world.current_potentials.copy()
        
        tagged_seekers = set()

        # Keep agents within the playable area
        for agent in world.agents:
            agent.state.p_pos = np.clip(agent.state.p_pos,-1.0,1.0)
            if agent.role == "guard":
                self.guard_territory(agent)

        # 1. Guards tag opposing seekers
        for guard in world.agents:
            if guard.role != "guard":
                continue
            for seeker in world.agents:
                if seeker.role != "seeker" or seeker.team == guard.team:
                    continue
                # Both must be on the guard's territory
                if not self.on_territory(guard, guard.team):
                    continue
                if not self.on_territory(seeker, guard.team):
                    continue
                if self.distance(guard, seeker) < 0.1:
                    # If seeker carries a flag, return it
                    if seeker.hasFlag:
                        self.drop_flag(world, seeker)
                        print(f"Drop!!! {seeker.name} dropped flag")

                    guard.step_tag +=1
                    seeker.step_tagged +=1

                    world.tag_count[guard.team] +=1
                    
                    
                    print(f"Tag!!! {guard.name} tagged {seeker.name}")
                    self.respawn(seeker, world)
                    tagged_seekers.add(seeker)

        # 2. Seekers pick up opposing flags
        for seeker in world.agents:
            if seeker.role != "seeker" or seeker in tagged_seekers or seeker.hasFlag:
                continue
            for flag in world.landmarks:
                if flag.team == seeker.team:
                    continue
                if getattr(flag, "carrier", None) is not None:
                    continue
                if self.distance(seeker, flag) < 0.1:
                    seeker.hasFlag = True
                    flag.carrier = seeker
                    seeker.step_pickup +=1
                    world.pickup_count[seeker.team] += 1
                    print(f"pickup!!! {seeker.name} picked up {flag.name}")

        # 3. Move carried flags and check for capture
        for flag in world.landmarks:
            if getattr(flag, "carrier", None) is None:
                continue
            seeker = flag.carrier
            flag.state.p_pos = seeker.state.p_pos.copy()
            # Win when the seeker returns to friendly territory
            if self.on_territory(seeker, seeker.team):
                world.winner = seeker.team
                world.game_over = True
                print(f"game over {seeker.team.upper()} team wins")
                break
        # update flag position when picked up
        for flag in world.landmarks:
            if flag.carrier is not None:
                flag.state.p_pos = flag.carrier.state.p_pos.copy()
        
        if world.step_count >= world.max_steps and not world.game_over:
            world.game_over = True
            world.winner = None
        world.current_potentials = {
        agent.name: self.potential(agent, world)
        for agent in world.agents}

    
    def drop_flag(self, world, seeker):
        dropped_any = False
        for flag in world.landmarks:
            if flag.carrier is seeker:
                flag.state.p_pos = seeker.state.p_pos.copy()
                flag.state.p_vel = np.zeros(world.dim_p)
                flag.carrier = None
                dropped_any = True

        if dropped_any:
            seeker.hasFlag = False
            seeker.step_dropped_flag += 1
            world.drop_count[seeker.team] += 1

    def done(self, agent, world):
        return world.game_over

