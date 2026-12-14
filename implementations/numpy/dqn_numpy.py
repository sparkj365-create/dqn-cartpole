"""Deep Q-Learning on CartPole, NumPy only (same algorithm as the Keras version)."""
from collections import deque
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

class CartPole:
    """Same physics, limits and rewards as Gymnasium CartPole-v1."""
    def reset(self):
        self.s, self.t = rng.uniform(-0.05, 0.05, 4), 0
        return self.s.copy()
    def step(self, a):
        x, v, th, w = self.s
        f = 10.0 if a == 1 else -10.0
        cos, sin = np.cos(th), np.sin(th)
        tmp = (f + 0.05 * w**2 * sin) / 1.1
        th_acc = (9.8*sin - cos*tmp) / (0.5 * (4/3 - 0.1*cos**2/1.1))
        x_acc = tmp - 0.05*th_acc*cos/1.1
        self.s = np.array([x + 0.02*v, v + 0.02*x_acc, th + 0.02*w, w + 0.02*th_acc])
        self.t += 1
        done = bool(abs(self.s[0]) > 2.4 or abs(self.s[2]) > 12*np.pi/180)
        return self.s.copy(), 1.0, done, self.t >= 500 and not done

class QNet:
    """4 -> 32 (ELU) -> 32 (ELU) -> 2, trained with Adam."""
    def __init__(self, sizes=(4, 32, 32, 2), lr=5e-4):
        self.p = []
        for i, o in zip(sizes[:-1], sizes[1:]):
            lim = np.sqrt(6/(i+o))
            self.p += [rng.uniform(-lim, lim, (i, o)), np.zeros(o)]
        self.m = [np.zeros_like(p) for p in self.p]
        self.v = [np.zeros_like(p) for p in self.p]
        self.lr, self.k = lr, 0
    def forward(self, X):
        self.acts, self.zs = [X], []
        h = X
        for l in range(3):
            z = h @ self.p[2*l] + self.p[2*l+1]
            self.zs.append(z)
            h = z if l == 2 else np.where(z > 0, z, np.expm1(np.minimum(z, 0)))
            self.acts.append(h)
        return h
    def train(self, X, actions, targets):
        Q = self.forward(X)
        idx = np.arange(len(X))
        grad = np.zeros_like(Q)
        # Huber loss gradient, only for the action actually taken
        grad[idx, actions] = np.clip(Q[idx, actions] - targets, -1, 1) / len(X)
        g = [None]*6
        for l in (2, 1, 0):
            g[2*l], g[2*l+1] = self.acts[l].T @ grad, grad.sum(0)
            if l:
                z = self.zs[l-1]
                grad = (grad @ self.p[2*l].T) * np.where(z > 0, 1, np.exp(np.minimum(z, 0)))
        self.k += 1
        for j in range(6):
            self.m[j] = 0.9*self.m[j] + 0.1*g[j]
            self.v[j] = 0.999*self.v[j] + 0.001*g[j]**2
            mh, vh = self.m[j]/(1-0.9**self.k), self.v[j]/(1-0.999**self.k)
            self.p[j] -= self.lr*mh/(np.sqrt(vh)+1e-7)

def run(seed, episodes=600):
    global rng
    rng = np.random.default_rng(seed)
    env, model, target = CartPole(), QNet(), QNet()
    target.p = [p.copy() for p in model.p]
    buf = deque(maxlen=10000)
    scores, best, best_p = [], 0, None
    for ep in range(episodes):
        s = env.reset()
        eps = max(1 - ep/300, 0.01)
        for step in range(500):
            a = int(rng.integers(2)) if rng.random() < eps else int(model.forward(s[None])[0].argmax())
            s2, r, done, trunc = env.step(a)
            buf.append((s, a, r, s2, done))
            s = s2
            if len(buf) >= 1000:
                batch = [buf[i] for i in rng.integers(len(buf), size=64)]
                S, A, R, S2, D = map(np.array, zip(*batch))
                # Double DQN: online net chooses, target net evaluates
                a2 = model.forward(S2).argmax(1)
                q2 = target.forward(S2)[np.arange(64), a2]
                model.train(S, A, R + 0.99*q2*(1-D))   # no bootstrap after a fall
                if model.k % 250 == 0:
                    target.p = [p.copy() for p in model.p]
            if done or trunc:
                break
        scores.append(step+1)
        if ep >= 150 and ep % 10 == 0:   # keep the best weights (guards against forgetting)
            ev = []
            for _ in range(10):
                e = env.reset()
                while True:
                    e, _, d, tr = env.step(int(model.forward(e[None])[0].argmax()))
                    if d or tr: break
                ev.append(env.t)
            if np.mean(ev) >= best:
                best, best_p = np.mean(ev), [p.copy() for p in model.p]
        if ep % 50 == 0:
            print(f"episode {ep:3d}  eps {eps:.2f}  mean(last 50) {np.mean(scores[-50:]):.1f}", flush=True)
    model.p = best_p
    test = []
    for _ in range(100):
        s = env.reset()
        while True:
            s, _, done, trunc = env.step(int(model.forward(s[None])[0].argmax()))
            if done or trunc: break
        test.append(env.t)
    return scores, test

if __name__ == "__main__":
    scores, test = run(seed=42)
    print(f"test over 100 episodes: mean {np.mean(test):.1f}, min {min(test)}, max {max(test)}")
    plt.plot(scores, lw=0.8); plt.xlabel("Episode"); plt.ylabel("Sum of rewards")
    plt.title("DQN on CartPole"); plt.savefig(Path(__file__).with_name("learning_curve.png"), dpi=150)
