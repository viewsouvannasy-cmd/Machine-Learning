import numpy as np
import matplotlib.pyplot as plt

n = 10

np.random.seed(42)


# genreal x training example
def get_x_train():
    return np.random.randint(100, 1000, n)


# general y training example
def get_y_train(x_train):
    return [i * np.random.randint(100, 200) for i in x_train]


# cost function W
def findBestWeight(x_train, y_train):

    best_cost = float("inf")
    best_w = None
    for w in range(100, 201):
        j = cost_formula(w, x_train, y_train)

        if j < best_cost:
            best_cost = j
            best_w = w

    return best_w


def cost_formula(w, x_train, y_train):
    m = x_train.shape[0]

    num_cost = []
    for i in range(m):
        cost = ((w * x_train[i] + 0) - y_train[i]) ** 2
        num_cost.append(cost)

    return sum(num_cost) / (m * 2)


def gradient_descent_compute_weight(x_train, y_train, w=0):
    m = x_train.shape[0]

    dw = 0

    for i in range(m):
        f_wb = w * x_train[i] + 0
        dw_i = (f_wb - y_train[i]) * x_train[i]
        dw += dw_i

    return dw / m


def gradient_descent(x_train, y_train, iterations, alpha, tol=1e-6):
    w = 0.0

    for _ in range(iterations):
        dw = gradient_descent_compute_weight(x_train, y_train, w)
        step = alpha * dw
        w -= step

        if abs(step) < tol:
            break

    print(w)
    return w


# create linear prediction
def generate_linear(w, b, x_train):
    m = x_train.shape[0]

    f_bw = np.zeros(m)
    for i in range(m):
        f_bw[i] = w * x_train[i] + b

    return f_bw


def main():
    x_train = get_x_train()
    y_train = get_y_train(x_train)

    b = 0
    w = findBestWeight(x_train, y_train)
    alpha = 1 / np.mean(x_train**2)

    gradient_descent(x_train, y_train, iterations=100, alpha=alpha)

    plt.scatter(x_train, y_train, marker="x", c="r")

    linear = generate_linear(w, b, x_train)

    plt.plot(x_train, linear, c="b")

    plt.title("House Prediction gradient descent algorithms")
    plt.xlabel("house size")
    plt.ylabel("house price")


main()
