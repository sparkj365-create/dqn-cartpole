# DQN CartPole

**A reinforcement learning agent that teaches itself to balance a pole on a moving cart.**

In CartPole, a pole is hinged on top of a cart. At every step the agent can only push the cart left or right, and it has to keep the pole from falling. Nobody tells it how: it starts by acting randomly and learns from trial and error using **Deep Q-Learning (DQN)**, where a small neural network estimates how much future reward each action will bring.

The main version is written in **NumPy only** (network, backpropagation, Adam and the CartPole physics). After training, it scored the maximum **500/500 in all 100 test episodes**.

![learning curve](implementations/numpy/learning_curve.png)

## Quick start

```bash
git clone https://github.com/sparkj365-create/dqn-cartpole.git
cd dqn-cartpole
pip install -r requirements/numpy.txt
python implementations/numpy/dqn_numpy.py
```

## Implementations

| Folder | What it uses | Status |
|---|---|---|
| `implementations/numpy` | NumPy, own CartPole-v1 physics | tested |
| `implementations/keras` | TensorFlow/Keras, Gymnasium | not run yet |

To try the Keras version: `pip install -r requirements/keras.txt`, then `python implementations/keras/dqn_keras.py`.

## How it works

1. The network reads 4 numbers (cart position and velocity, pole angle and angular velocity) and outputs a Q-value for each of the 2 actions.
2. The agent explores with an ε-greedy policy (ε decays from 1.0 to 0.01).
3. Experiences go into a replay buffer, and training uses random batches from it.
4. A separate target network and Double DQN keep the learning targets stable.
5. The best weights seen during training are kept for testing.

Settings: γ = 0.99, learning rate 5e-4, batch size 64, Huber loss, target sync every 250 training steps. Results depend on the random seed and library versions.
