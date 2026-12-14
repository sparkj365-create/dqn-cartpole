"""Deep Q-Learning on CartPole-v1 with Keras. pip install -r requirements/keras.txt"""
from collections import deque
import numpy as np
import tensorflow as tf
import gymnasium as gym

tf.keras.utils.set_random_seed(42)
rng = np.random.default_rng(42)
env = gym.make("CartPole-v1")
n_outputs = 2

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(4,)),
    tf.keras.layers.Dense(32, activation="elu"),
    tf.keras.layers.Dense(32, activation="elu"),
    tf.keras.layers.Dense(n_outputs),
])
target = tf.keras.models.clone_model(model)
target.set_weights(model.get_weights())

optimizer = tf.keras.optimizers.Adam(learning_rate=5e-4)
loss_fn = tf.keras.losses.Huber()
replay_buffer = deque(maxlen=10_000)
gamma, batch_size = 0.99, 64


def epsilon_greedy_policy(state, epsilon=0.0):
    if rng.random() < epsilon:
        return int(rng.integers(n_outputs))
    return int(model(state[np.newaxis])[0].numpy().argmax())  # faster than predict()


def sample_experiences():
    batch = [replay_buffer[i] for i in rng.integers(len(replay_buffer), size=batch_size)]
    S, A, R, S2, D = map(np.array, zip(*batch))
    return S.astype(np.float32), A, R.astype(np.float32), S2.astype(np.float32), D.astype(np.float32)


@tf.function
def training_step(S, A, R, S2, D):
    best_next = tf.argmax(model(S2), axis=1)                      # Double DQN
    next_q = tf.gather(target(S2), best_next, batch_dims=1)
    y = R + gamma * next_q * (1.0 - D)   # D is "terminated" only, not "truncated"
    with tf.GradientTape() as tape:
        q = tf.gather(model(S), A, batch_dims=1)
        loss = loss_fn(y, q)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))


def evaluate(n_episodes):
    totals = []
    for _ in range(n_episodes):
        state, _ = env.reset()
        total, over = 0.0, False
        while not over:
            state, reward, done, truncated, _ = env.step(epsilon_greedy_policy(state))
            total, over = total + reward, done or truncated
        totals.append(total)
    return np.mean(totals)


best_score, train_steps = 0, 0
for episode in range(600):
    state, _ = env.reset(seed=int(rng.integers(1_000_000)))
    epsilon = max(1 - episode / 300, 0.01)
    for step in range(500):
        action = epsilon_greedy_policy(state, epsilon)
        next_state, reward, done, truncated, _ = env.step(action)
        replay_buffer.append((state, action, reward, next_state, done))
        state = next_state
        if len(replay_buffer) >= 1000:
            training_step(*sample_experiences())
            train_steps += 1
            if train_steps % 250 == 0:
                target.set_weights(model.get_weights())
        if done or truncated:
            break
    if episode >= 150 and episode % 10 == 0:
        score = evaluate(10)
        print(f"episode {episode}  eval {score:.1f}")
        if score >= best_score:
            best_score, best_weights = score, model.get_weights()
        if score >= 500:
            break

model.set_weights(best_weights)
print("test mean over 100 episodes:", evaluate(100))
