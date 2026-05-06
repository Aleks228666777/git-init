import gymnasium as gym
import numpy as np
import random
import os
import pygame
import sys
import time
import shutil
from datetime import datetime

class AgentBrain:
    def __init__(self, n_states, n_actions, lr=0.5, gamma=0.99, eps=1.0):
        self.q_table = np.zeros([n_states, n_actions])
        self.lr, self.gamma, self.epsilon = lr, gamma, eps
        self.eps_decay, self.eps_min = 0.0001, 0.001

    def get_action(self, state, train=True):
        if train and random.random() < self.epsilon:
            return random.randint(0, 3)
        return np.argmax(self.q_table[state])

    def update_q(self, s, a, r, s_n, d):
        target = r + self.gamma * np.max(self.q_table[s_n]) * (1 - d)
        self.q_table[s, a] += self.lr * (target - self.q_table[s, a])

    def update_epsilon(self):
        self.epsilon = max(self.eps_min, self.epsilon - self.eps_decay)

class StorageManager:
    def __init__(self):
        self.base_dir = "MEGA_WIN"
        if os.path.exists(self.base_dir): shutil.rmtree(self.base_dir)
        self.session_dir = os.path.join(self.base_dir, datetime.now().strftime('%Y%m%d_%H%M%S'))
        os.makedirs(self.session_dir, exist_ok=True)

    def save_q_table(self, q_table):
        path = os.path.join(self.session_dir, "BIG_Q_TABLE.csv")
        np.savetxt(path, q_table, delimiter=",", header="Left,Down,Right,Up", comments='')

class FrozenLakeApp:
    def __init__(self):
        self.train_episodes = 8000
        self.env_t = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)
        self.env_v = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False, render_mode="human")
        self.brain = AgentBrain(self.env_t.observation_space.n, self.env_t.action_space.n)
        self.storage = StorageManager()

    def run_training(self):
        for e in range(self.train_episodes):
            s, _ = self.env_t.reset()
            done = False
            while not done:
                a = self.brain.get_action(s)
                sn, r, t, tr, _ = self.env_t.step(a)
                if t and r == 0: r = -0.1
                self.brain.update_q(s, a, r, sn, t)
                s, done = sn, t or tr
            self.brain.update_epsilon()
            if (e + 1) % 100 == 0:
                sys.stdout.write(f"\rОбучение: {e+1}/{self.train_episodes}")
                sys.stdout.flush()
        self.storage.save_q_table(self.brain.q_table)

    def run_demo(self):
        print("\nВывод обучения:")
        pygame.init()
        s, _ = self.env_v.reset()
        done = False
        while not done:
            pygame.event.pump()
            a = self.brain.get_action(s, train=False)
            s, r, t, tr, _ = self.env_v.step(a)
            done = t or tr
            time.sleep(0.3) 
        time.sleep(1)
        self.terminate()

    def terminate(self):
        self.env_v.close()
        self.env_t.close()
        pygame.quit()
        sys.exit()

if __name__ == "__main__":
    app = FrozenLakeApp()
    app.run_training()
    app.run_demo()
