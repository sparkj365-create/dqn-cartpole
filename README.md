# DQN CartPole

Deep Q-Learning for the CartPole balancing task, implemented twice:

| Implementation | Network / training | Environment | Status |
|---|---|---|---|
| `implementations/numpy` | written from scratch (backprop + Adam) | own re-implementation of CartPole-v1 physics | tested |
| `implementations/keras` | Keras / TensorFlow | Gymnasium `CartPole-v1` | syntax-checked only, not run yet |

## Run

Run from the repository root, inside a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

NumPy version:

```bash
pip install -r requirements/numpy.txt
python implementations/numpy/dqn_numpy.py
```

It prints the training progress and saves `learning_curve.png` next to the script.

Keras version (TensorFlow may not yet support the newest Python release):

```bash
pip install -r requirements/keras.txt
python implementations/keras/dqn_keras.py
```

## Method

- Experience replay (10,000 transitions, batch size 64)
- ε-greedy exploration, decaying from 1.0 to 0.01 over 300 episodes
- Target network, synced every 250 training steps
- Double DQN targets: `y = r + γ · Q_target(s', argmax_a Q_online(s', a))`, γ = 0.99
- No bootstrapping when the pole falls (terminated); bootstrapping is kept on time-limit truncation
- Huber loss, Adam with learning rate 5e-4
- Best weights (by greedy evaluation) are restored at the end

## Result (NumPy version, seed 42)

Average reward of **500 / 500** over 100 greedy test episodes. Results depend on the seed and library versions.

## Learning curve

![learning curve](implementations/numpy/learning_curve.png)
