import llfbench as gym

ENV_ID = "llf-alfworld-v0"   # confirm with the registry listing below

env = gym.make(ENV_ID, feedback_type=('r', 'hn', 'hp'))
observation, info = env.reset(seed=0)
# print(info)   # check what extra info is available

def txt(x):
    return "" if x is None else str(x)

done = False
cumulative_reward = 0.0

while not done:
    prompt = "\n".join([
        txt(observation['observation']),
        txt(observation['instruction']),
        txt(observation['feedback']),
        'Action: ',
    ])
    action = input(prompt).strip()   # plain text command, e.g. "go to countertop 1"

    observation, reward, terminated, truncated, info = env.step(action)
    cumulative_reward += reward
    # print(f"reward={reward} terminated={terminated} truncated={truncated}")
    done = terminated or truncated

env.close()
print(f'Episode reward: {cumulative_reward}')

    
    
