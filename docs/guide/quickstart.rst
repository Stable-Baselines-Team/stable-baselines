.. _quickstart:

===============
Getting Started
===============

Stable-Baselines3 follows a scikit-learn–like interface for Reinforcement Learning algorithms.
Models are created, trained using `.learn()`, and used for prediction via `.predict()`.

Quick Example: Train PPO on CartPole
=====================================

Before running the example, install the required dependencies:

.. code-block:: bash

   pip install stable-baselines3[extra]
   pip install gymnasium[box2d]

Basic Training Example
----------------------

.. code-block:: python

   from stable_baselines3.common.vec_env import DummyVecEnv
   from stable_baselines3 import PPO
   import gymnasium as gym

   # Create a vectorized environment
   env = DummyVecEnv([lambda: gym.make("CartPole-v1")])

   # Create the model
   model = PPO("MlpPolicy", env, verbose=1)

   # Train the model
   model.learn(total_timesteps=10000)

   # Test the trained model
   obs = env.reset()
   for _ in range(1000):
       action, _ = model.predict(obs, deterministic=True)
       obs, reward, done, info = env.step(action)
       env.render()

Explanation
-----------

- ``DummyVecEnv`` wraps the environment into a vectorized format required by Stable-Baselines3.
- ``"MlpPolicy"`` specifies a Multi-Layer Perceptron policy (default for non-image tasks).
- ``learn(total_timesteps=10000)`` trains the agent.
- ``predict()`` selects actions from the trained model.
- ``deterministic=True`` ensures consistent evaluation behavior.

One-Liner Training
==================

If the environment is registered in Gymnasium and the default policy is appropriate,
a model can be trained in a single line:

.. code-block:: python

   from stable_baselines3 import PPO

   model = PPO("MlpPolicy", "CartPole-v1").learn(10000)

This automatically:
- Creates the environment
- Wraps it properly
- Trains the model

.. figure:: https://cdn-images-1.medium.com/max/960/1*R_VMmdgKAY0EDhEjHVelzw.gif

   Define and train a Reinforcement Learning agent in one line of code!
