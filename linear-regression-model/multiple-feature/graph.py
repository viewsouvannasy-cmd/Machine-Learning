import matplotlib.pyplot as plt
import numpy as np


from compute import gradient_descent
from training_data import X_train, y_train


# this function is use to check that gradient descent
# working correctly
def check_gradient_descent(alpha, num_iters):

    _, _, j_history = gradient_descent(alpha, num_iters)
    list_iters = np.arange(0, num_iters)

    plt.plot(list_iters, j_history, label="Learning curve")
    plt.title("Learning curve")
    plt.xlabel("#iteration")
    plt.ylabel("j(w(vector),b)")


def try_learning_rate(alpha_list, num_iters, cols=2):

    list_iters = np.arange(0, num_iters)

    rows = int(np.ceil(len(alpha_list) / cols))

    _, axes = plt.subplots(
        rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False, constrained_layout=True
    )

    for ax, alpha in zip(axes.flat, alpha_list):
        _, _, j_history = gradient_descent(alpha, num_iters)

        ax.plot(list_iters, j_history, label=f"alpha {alpha}")
        ax.set_title(f"alpha = {alpha}")
        ax.set_xlabel("#iteration")
        ax.set_ylabel("j(w(vector),b)")
        ax.legend()


def try_learning_rate_one_frame(alpha_list, num_iters):
    list_iters = np.arange(0, num_iters)

    for alpha in alpha_list:
        _, _, j_history = gradient_descent(alpha, num_iters)

        (line,) = plt.plot(list_iters, j_history)

        plt.text(
            num_iters - 1,
            j_history[-1],
            f" alpha = {alpha}",
            color=line.get_color(),
            va="center",
        )

    plt.xlim(right=num_iters * 1.2)
    plt.title("Try learning rate")
    plt.xlabel("#iteration")
    plt.ylabel("j(w(vector),b)")


def feature_target_scatter():
    n = X_train.shape[1]

    feature_list = ["size", "bedrooms", "floors", "age"]

    _, axes = plt.subplots(1, n, figsize=(4 * n, 4), sharey=True, squeeze=False)

    for i, ax in enumerate(axes[0]):
        ax.scatter(X_train[:, i], y_train)
        ax.set_xlabel(f"{feature_list[i]}")

    axes[0, 0].set_ylabel("Price (1000$)")
