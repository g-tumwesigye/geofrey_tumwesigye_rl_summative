from setuptools import setup, find_packages

setup(
    name="wombguard",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        'gymnasium',
        'stable-baselines3',
        'pygame',
        'numpy',
        'imageio'
    ],
    package_data={
        'environment': ['../assets/fonts/*', '../assets/icons/*'],
    },
    python_requires='>=3.8',
)
