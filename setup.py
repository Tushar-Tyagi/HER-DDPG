from setuptools import setup, find_packages

setup(
    name="her-ddpg",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "gymnasium>=0.29.0",
        "numpy>=1.24.0",
        "mujoco>=2.3.0",
        "wandb>=0.15.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
        "tensorboard>=2.13.0",
        "matplotlib>=3.7.0",
        "imageio>=2.31.0",
        "imageio[ffmpeg]>=2.31.0",
    ],
    author="Tushar Tyagi",
    description="HER-DDPG implementation in PyTorch",
    python_requires=">=3.8",
)
