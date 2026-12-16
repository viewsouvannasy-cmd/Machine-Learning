import numpy as np
import matplotlib.pyplot as plt
from graph import learning_curve_graph

X_train = np.array([[2104, 5, 1, 45], [1416, 3, 2, 40], [852, 2, 1, 35]])
y_train = np.array([460, 232, 178])


def z_score_normalization(x):
    # find the mean of each column/feature
    mu = np.mean(x, axis=0)

    # find the standard deviation of each column/feature
    sigma = np.std(x, axis=0)

    # X normalized
    return (x - mu) / sigma, mu, sigma


X_norm, mu, sigma = z_score_normalization(X_train)


def compute_cost(w, b):
    m = X_norm.shape[0]
    cost = 0.0

    for i in range(m):
        f_wb_i = np.dot(w, X_norm[i]) + b
        cost += (f_wb_i - y_train[i]) ** 2

    cost = cost / (2 * m)

    return cost


# find derivative
def compute_gradient(w, b):
    m, n = X_norm.shape

    dj_dw = np.zeros(n)
    dj_db = 0.0

    for i in range(m):
        err = (np.dot(w, X_norm[i]) + b) - y_train[i]
        for j in range(n):
            dj_dw[j] = dj_dw[j] + err * X_norm[i, j]
        dj_db = dj_db + err
    dj_dw = dj_dw / m
    dj_db = dj_db / m

    return dj_dw, dj_db


# find minimun value parameter w and b
def gradient_descent(alpha=0.3, num_iters=100):
    n = X_norm.shape[1]

    w = np.zeros(n)
    b = 0.0

    j_history = []

    for _ in range(num_iters):
        dj_dw, dj_db = compute_gradient(w, b)

        j_history.append(compute_cost(w, b))
        w = w - (alpha * dj_dw)
        b = b - (alpha * dj_db)

    return w, b, j_history


def predict(x_i, w, b):
    x_norm = (np.array(x_i) - mu) / sigma
    return np.dot(w, x_norm) + b


iteration = 10
alpha = 0.3
w, b, j_history = gradient_descent(alpha, iteration)


learning_curve_graph(j_history, iteration)
