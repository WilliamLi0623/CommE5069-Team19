import llfbench as gym

ENV_ID = "llf-gridworld-v0"
# Environments in the benchmark are registered following
# the naming convention of llf-*
env = gym.make(ENV_ID, feedback_type=('r', 'hn', 'hp'))
# First observation is acquired by resetting the environment
observation, info = env.reset()

def txt(x):
    return "" if x is None else str(x)

done = False
cumulative_reward = 0.0

while not done:
    # Observation is dict having 'observation', 'instruction', 'feedback'
    # Here we print the observation and ask the user for an action
    prompt = "\n".join([
        txt(observation['observation']),
        txt(observation['instruction']),
        txt(observation['feedback']),
        'Action: ',
    ])
    action = int(input(prompt))

    # Gridworld has a text action space, so TextWrapper is not needed
    # to parse a valid action from the input string
    observation, reward, terminated, truncated, info = env.step(action)
    
    # reward is never revealed to the agent; only used for evaluation
    cumulative_reward += reward
    done = terminated or truncated

env.close()
print(f'Episode reward: {cumulative_reward}')