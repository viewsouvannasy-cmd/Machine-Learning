import numpy as np


def generate_data(n=10, seed=42):
    np.random.seed(seed)
    x_train = np.random.randint(100, 1000, n)
    y_train = [i * np.random.randint(100, 200) for i in x_train]
    return x_train, y_train


x_train, y_train = generate_data()
