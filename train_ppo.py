import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

# 导入你写好的环境
from module_4 import BilliardEnv

def main():
    print("==================================================")
    print(" 开始启动强化学习训练 (PPO Agent)")
    print("==================================================\n")

    # 1. 实例化环境 (先用最基础的 2 球场景：1母球 + 1目标球)
    env = BilliardEnv(num_balls=2, max_steps=10)
    
    # 2. 环境合规性检查 (Gymnasium API 验证)
    print("  [检查] 正在验证 Gymnasium 环境接口合规性...")
    check_env(env, warn=True)
    print("  [通过] 环境接口符合规范！\n")

    # 3. 包装向量化环境 (SB3 的标准要求)
    vec_env = DummyVecEnv([lambda: env])

    # 4. 初始化 PPO 算法模型
    # 使用简单的 MLP 策略网络，这对于低维度的物理状态特征非常合适
    model = PPO("MlpPolicy", vec_env, verbose=1, learning_rate=3e-4)

    # 5. 开始试运行训练 (先跑 5000 步测试是否会崩溃)
    print("  [训练] 开始执行 PPO 试训练 (5000 Timesteps)...")
    model.learn(total_timesteps=5000)
    
    # 6. 保存模型
    os.makedirs("models", exist_ok=True)
    model.save("models/ppo_billiard_v1")
    print("\n  [成功] 模型已保存至 models/ppo_billiard_v1.zip")

if __name__ == "__main__":
    main()