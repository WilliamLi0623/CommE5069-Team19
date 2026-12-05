import llfbench as gym
import cv2
import numpy as np

# Environments in the benchmark are registered following
# the naming convention of llf-*
ENV_ID = "llf-metaworld-hand-insert-v2"   # replace with what the registry printed

env = gym.make(ENV_ID, visual=True)
env = gym.envs.env_wrappers.TextWrapper(env)
observation, info = env.reset()
print("Info: " + str(info))

done = False
cumulative_reward = 0.0

while not done:
    frame = observation.get('image') if isinstance(observation, dict) else None
    if frame is None:
        # 注意：這裡不傳任何參數
        frame = env.unwrapped.render() 
    if isinstance(frame, np.ndarray):
        img_flipped = frame[::-1, :, :]
        cv2.imshow("Meta-World", cv2.cvtColor(img_flipped, cv2.COLOR_RGB2BGR))
        cv2.waitKey(1)
    else:
        print("Frame type:", type(frame))
    # Observation is dict having 'observation', 'instruction', 'feedback'
    # Here we print the observation and ask the user for an action
    
    inst = observation['instruction'] or ''
    obs = observation['observation'] or ''
    fb = observation['feedback'] or ''
    if isinstance(obs, dict):
        obs_display = obs.get('text', '')
    else:
        obs_display = str(obs)
    
    action = input(
        "Instruction: " + str(inst) + '\n' +
        "Observation: " + str(obs_display) + '\n' +
        "Feedback: " + str(fb) + '\n' +
        'Action: '
    )
    try:
        observation, reward, terminated, truncated, info = env.step(action)
        print(f"reward={reward} terminated={terminated} truncated={truncated}, info={info}")
    except Exception as e:
        print(f"\n Wrong format: {e} example: [0.11, 0.57, 0.12, 0.0]\n")

    cumulative_reward += reward
    done = terminated or truncated or info['success']

env.close()
print(f'Episode reward: {cumulative_reward}')