import numpy as np
import matplotlib.pyplot as plt

from data import x_train, y_train


def gradient_descent_compute(w=0, b=0):
    m = x_train.shape[0]

    dw = 0
    db = 0

    for i in range(m):
        f_wb = w * x_train[i] + b
        dw_i = (f_wb - y_train[i]) * x_train[i]
        db_i = f_wb - y_train[i]
        dw += dw_i
        db += db_i

    return dw / m, db / m


def gradient_descent(iterations, alpha, tol=1e-6):
    w = 0.0
    b = 0.0

    for _ in range(iterations):
        dw, db = gradient_descent_compute(w, b)
        step_w = alpha * dw
        step_b = alpha * db
        w -= step_w
        b -= step_b

        if abs(step_w) < tol and abs(step_b) < tol:
            break

    return w, b


def predict_compute(w, b, x_input):
    return w * x_input + b


# create linear prediction
def generate_linear(w, b):
    m = x_train.shape[0]

    f_bw = np.zeros(m)
    for i in range(m):
        f_bw[i] = w * x_train[i] + b

    return f_bw


def main(x_input):
    H = np.array([[np.mean(x_train**2), np.mean(x_train)], [np.mean(x_train), 1.0]])

    lam_max = np.linalg.eigvalsh(H).max()
    alpha = 1 / lam_max
    iterations = 10000

    w, b = gradient_descent(iterations=iterations, alpha=alpha)

    plt.scatter(x_train, y_train, marker="x", c="r", label="Actual values")

    linear = generate_linear(w, b)

    y_hat = predict_compute(w, b, x_input)

    plt.plot(x_train, linear, c="b", label="Model Prediction")

    plt.plot([x_input, x_input], [0, y_hat], c="y")
    plt.plot([0, x_input], [y_hat, y_hat], c="y")
    plt.scatter(
        [x_input],
        [y_hat],
        s=100,
        c="white",
        edgecolors="black",
        linewidths=1.5,
        label="Y-hat",
    )

    plt.title("House Prediction Price gradient descent algorithms")
    plt.xlabel("house size")
    plt.ylabel("house price")
    plt.legend()
    plt.show()

    print(f"House {x_input} size prediction price: {y_hat:.2f}$")


main(555)
