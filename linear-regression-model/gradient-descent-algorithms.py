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
# def findBestWeight(x_train, y_train):

#     best_cost = float("inf")
#     best_w = None
#     for w in range(100, 201):
#         j = cost_formula(w, x_train, y_train)

#         if j < best_cost:
#             best_cost = j
#             best_w = w

#     return best_w


# def cost_formula(w, x_train, y_train):
#     m = x_train.shape[0]

#     num_cost = []
#     for i in range(m):
#         cost = ((w * x_train[i] + 0) - y_train[i]) ** 2
#         num_cost.append(cost)

#     return sum(num_cost) / (m * 2)


def gradient_descent_compute(x_train, y_train, w=0, b=0):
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


def gradient_descent(x_train, y_train, iterations, alpha, tol=1e-6):
    w = 0.0
    b = 0.0

    for _ in range(iterations):
        dw, db = gradient_descent_compute(x_train, y_train, w, b)
        step_w = alpha * dw
        step_b = alpha * db
        w -= step_w
        b -= step_b

        if abs(step_w) < tol and abs(step_b) < tol:
            break

    return w, b


def predict_compute(w, b, x_input):
    return w * x_input - b


# create linear prediction
def generate_linear(w, b, x_train):
    m = x_train.shape[0]

    f_bw = np.zeros(m)
    for i in range(m):
        f_bw[i] = w * x_train[i] + b

    return f_bw


def main(x_input):
    x_train = get_x_train()
    y_train = get_y_train(x_train)

    H = np.array([[np.mean(x_train**2), np.mean(x_train)], [np.mean(x_train), 1.0]])

    lam_max = np.linalg.eigvalsh(H).max()
    alpha = 1 / lam_max
    iterations = 100

    w, b = gradient_descent(x_train, y_train, iterations=iterations, alpha=alpha)

    plt.scatter(x_train, y_train, marker="x", c="r", label="Actual values")

    linear = generate_linear(w, b, x_train)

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

    plt.title("House Prediction gradient descent algorithms")
    plt.xlabel("house size")
    plt.ylabel("house price")
    plt.legend()
    plt.show()

    print(f"{x_input} size = {y_hat:.2f}$")


main(800)
