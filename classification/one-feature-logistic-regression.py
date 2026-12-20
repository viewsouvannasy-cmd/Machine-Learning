import numpy as np
import matplotlib.pyplot as plt

x_train = np.array([0.0, 1, 2, 3, 4, 5, 10])
y_train = np.array([0, 0, 0, 1, 1, 1, 1])


def sigmoid(z):
    g = 1 / (1 + np.exp(-z))
    return g


def cost_function():
    best_cost = float("inf")
    best_w, best_b = None, None

    for w in np.arange(0, 10.01, 0.1):
        for b in np.arange(-30, 5.01, 0.1):

            cost = formula(w, b)

            if cost < best_cost:
                best_cost = cost
                best_w, best_b = w, b

    return best_w, best_b


def formula(w, b):
    m = x_train.shape[0]

    cost = 0

    for i in range(m):
        z = w * x_train[i] + b
        f_wb = sigmoid(z)
        loss = loss_function(y_hat=f_wb, actual_y=y_train[i])
        cost += loss

    return cost / m


def loss_function(y_hat, actual_y):

    if actual_y == 1:
        return -np.log(y_hat)
    else:
        return -np.log(1 - y_hat)


def main(x_input):
    pos = y_train == 1
    neg = y_train == 0

    w, b = cost_function()
    z = w * x_input + b
    g = sigmoid(z)
    prediction = 1 if g > 0.5 else 0
    print(prediction)

    plt.scatter(x_train[pos], y_train[pos], marker="x", s=80, c="r", label="y=1")
    plt.scatter(x_train[neg], y_train[neg], marker="o", s=80, label="y=0")

    xs = np.linspace(-1, x_train[-1], 200)
    plt.plot(xs, sigmoid(w * xs + b), c="green", label="sigmoid")

    boundary = -b / w
    plt.axvline(boundary, ls="--", c="gray", label=f"boundary x={boundary:.2f}")
    plt.axhline(0.5, ls=":", c="lightgray")

    plt.scatter(
        [x_input], [prediction], marker="*", s=100, c="gold", label="our prediction"
    )

    plt.title("One feature")
    plt.ylabel("y")
    plt.xlabel("tumor size")
    plt.legend()


main(7)
