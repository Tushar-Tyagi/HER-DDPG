class Config:
    ENV_NAME = "FetchReach-v1"
    MAX_EPISODES = 200
    MAX_STEPS = 50
    GAMMA = 0.98
    TAU = 0.05
    ACTOR_LR = 1e-3
    CRITIC_LR = 1e-3
    BUFFER_SIZE = int(1e6)
    BATCH_SIZE = 256
    HER_K = 4  # number of hindsight samples per transition
