import numpy as np
import matplotlib.pyplot as plt

X_train = np.array([[0.5, 1.5], [1, 1], [1.5, 0.5], [3, 0.5], [2, 2], [1, 2.5]])
y_train = np.array([0, 0, 0, 1, 1, 1])


def check_gradient_descent(j_history, num_iters):

    plt.plot(np.arange(0, num_iters), j_history, label="Learning curve")
    plt.title("check gradient descent")
    plt.xlabel("#iteration")
    plt.ylabel("J(w(vector), b)")


def sigmoid(z):
    g = 1 / (1 + np.exp(-z))
    return g


def compute_cost(w, b):
    m = X_train.shape[0]

    cost = 0

    for i in range(m):
        f_wb = sigmoid(np.dot(w, X_train[i]) + b)
        loss = loss_function(y_hat=f_wb, actual_y=y_train[i])
        cost += loss

    return cost / m


def loss_function(y_hat, actual_y):
    if actual_y == 1:
        return -np.log(y_hat)
    else:
        return -np.log(1 - y_hat)


def compute_gradient(w, b):
    m, n = X_train.shape

    dj_dw = np.zeros(n)
    dj_db = 0.0

    for i in range(m):
        err = sigmoid(np.dot(w, X_train[i]) + b) - y_train[i]
        for j in range(n):
            dj_dw[j] += err * X_train[i, j]
        dj_db += err

    dj_dw = dj_dw / m
    dj_db = dj_db / m

    return dj_dw, dj_db


def gradient_descent(alpha=0.01, num_iters=100):

    w = np.zeros(2)
    b = 0.0

    j_history = []

    for _ in range(num_iters):
        dj_dw, dj_db = compute_gradient(w, b)

        j_history.append(compute_cost(w, b))

        w = w - alpha * dj_dw
        b = b - alpha * dj_db

    return w, b, j_history


def predict(probaility, threshold=0.5):
    return 1 if probaility >= threshold else 0


def main(x_input):
    pos = y_train == 1
    neg = y_train == 0

    alpha = 1
    iterations = 600

    w, b, j_history = gradient_descent(alpha, iterations)

    probaility = sigmoid(np.dot(w, x_input) + b)
    print(f"{probaility:.4f}")
    print(predict(probaility, 0.5))

    # plot the decsion boundary
    x0 = -b / w[0]
    x1 = -b / w[1]
    plt.plot([0, x0], [x1, 0])

    plt.scatter(
        X_train[pos, 0], X_train[pos, 1], marker="X", c="r", s=80, label="y = 1"
    )
    plt.scatter(X_train[neg, 0], X_train[neg, 1], marker="o", s=80, label="y = 0")
    plt.scatter([x_input[0]], [x_input[1]], marker="*", s=80)
    plt.legend()
    plt.ylabel(r"$x_1$")
    plt.xlabel(r"$x_0$")


main([2, 1.5])
