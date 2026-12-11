# %%
import matplotlib.pylab as plt
import numpy as np

from data import x_train, y_train


# cretae linear line
def compute_predict_output(w, b):
    m = x_train.shape[0]
    f_wb = np.zeros(m)
    for i in range(m):
        f_wb[i] = w * x_train[i] + b

    return f_wb


# find best cost function
def findWeightAndBias():

    best_cost = float("inf")
    best_w = None
    best_b = None

    for w in np.arange(100, 201, 0.1):
        b = np.mean(y_train) - w * np.mean(x_train)
        cost = formula(w, b)
        if best_cost > cost:
            best_cost = cost
            best_w = w
            best_b = b

    return {"w": best_w, "b": best_b, "cost": best_cost}


# cost function find w (Weight) and b (Bias)
def formula(w, b):
    m = x_train.shape[0]
    return np.sum((w * x_train + b - y_train) ** 2) / (2 * m)


# cost function graph that have only weight and fixd bias to 0
# the minimun w in main and this function will not be the same
def cost_function_graph_w(w_input):

    cost_list = []

    w_list = np.arange(100, 201)

    for w in w_list:
        cost = formula(w, 0)
        cost_list.append(cost)

    plt.plot(w_list, cost_list)

    plt.ticklabel_format(style="plain", axis="y")

    j_w = formula(w_input, 0)

    plt.scatter(w_input, j_w, c="r")

    plt.title("Square error cost function (W)")
    plt.xlabel("W")
    plt.ylabel("J(w)")

    plt.show()


# genrate 3d cost function graph
def cost_function_3D_graph(w, b):

    w_list = np.linspace(w - 50, w + 50, 101)

    b_best = np.mean(y_train) - w_list * np.mean(x_train)
    b_list = np.linspace(min(b_best.min(), b), max(b_best.max(), b), 101)

    W, B = np.meshgrid(w_list, b_list)
    cost = np.vectorize(formula)(W, B)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    surface = ax.plot_surface(W, B, cost, cmap="viridis", alpha=0.8)

    ax.scatter(
        w,
        b,
        formula(w, b),
        color="black",
        s=60,
        label="Your point",
    )

    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    ax.scatter(W[i, j], B[i, j], cost[i, j], color="red", s=60, label="Minimum")

    ax.set_title("cost function (w , b)")
    ax.set_xlabel("W")
    ax.set_ylabel("B")
    ax.set_zlabel("J(w, b)")
    ax.legend()
    fig.colorbar(surface, shrink=0.6)


def main(x_input):
    # best w and b
    best_cost = findWeightAndBias()

    # priction results
    y_hat = best_cost["w"] * x_input + best_cost["b"]

    linear = compute_predict_output(best_cost["w"], best_cost["b"])

    # plot linear
    plt.plot(x_train, linear, c="b", label="Model Prediction")

    # draw x and y line
    plt.plot([x_input, x_input], [0, y_hat], c="pink")
    plt.plot([0, x_input], [y_hat, y_hat], c="pink")

    # Set plot
    plt.scatter(
        x_train,
        y_train,
        marker="x",
        c="r",
        label="Actually Values",
    )

    # Y-hat point
    plt.scatter(
        x_input,
        y_hat,
        s=100,
        c="white",
        edgecolors="black",
        linewidths=1.5,
        label="Y-hat",
    )

    # Set title
    plt.title("House Prediction Price square error cost function")
    # Set x-aisa
    plt.xlabel("size (m)")
    # Set y-aisa
    plt.ylabel("price ($)")

    plt.legend()
    plt.show()

    print(f"House {x_input} size prediction price: {y_hat:.2f}$")


main(555)

# generate cost function w graph
# cost_function_graph_w(145.29999999999742)

# cost_function_3D_graph(145.29999999999742, 4622.630000001118)
# %%
