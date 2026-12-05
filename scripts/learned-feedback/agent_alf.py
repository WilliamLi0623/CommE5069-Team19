import llfbench as gym
import cv2
import numpy as np

# Environments in the benchmark are registered following
# the naming convention of llf-*

env = gym.make('llf-alfworld-v0', visual=True)
env = gym.envs.env_wrappers.TextWrapper(env)

done = False
cumulative_reward = 0.0

# First observation is acquired by resetting the environment

observation, info = env.reset()
print("Info: " + str(info))

while not done:

    frame = observation.get('image') if isinstance(observation, dict) else None
    if frame is None:
        # 注意：這裡不傳任何參數
        frame = env.unwrapped.render() 
    if isinstance(frame, np.ndarray):
        img_flipped = frame[::-1, :, :]
        cv2.imshow("Alf-World", cv2.cvtColor(img_flipped, cv2.COLOR_RGB2BGR))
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
    
    while True:
        action = input(
            "Instruction: " + str(inst) + '\n' +
            "Observation: " + str(obs_display) + '\n' +
            "Feedback: " + str(fb) + '\n' +
            'Action: '
        )
        """action = input( "Info: " + str(info) + '\n' +
                    "Instruction: " + str(observation.get('instruction', '')) + '\n' +
                    "Observation: " + str(observation.get('observation', '')) + '\n' +
                    "Feedback: " + str(observation.get('feedback', '')) + '\n' +
                    'Action: ' )"""
        try:
            observation, reward, terminated, truncated, info = env.step(action)
            break  # 執行成功才跳出輸入迴圈
        except Exception as e:
            print(f"\n[輸入格式錯誤] {e}，請重新輸入（例如：0/1/2/3）！\n")

    # Gridworld has a text action space, so TextWrapper is not needed
    # to parse a valid action from the input string        
    
    print("Info: " + str(info))

    # reward is never revealed to the agent; only used for evaluation

    cumulative_reward += reward

    # terminated and truncated follow the same semantics as in Gymnasium

    done = terminated or truncated

print(f'Episode reward: {cumulative_reward}')

