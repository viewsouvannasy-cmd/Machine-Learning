# %%
import matplotlib.pylab as plt
import numpy as np

n = 10

np.random.seed(42)


# genreal x training example
def get_x_train():
    return np.random.randint(100, 1000, n)


# general y training example
def get_y_train(x_train):
    return [i * np.random.randint(100, 200) for i in x_train]


# cretae linear line
def compute_predict_output(w, b, x_train):
    m = x_train.shape[0]
    f_wb = np.zeros(m)
    for i in range(m):
        f_wb[i] = w * x_train[i] + b

    return f_wb


# find best cost function
def findWeightAndBias(x, y):

    best_cost = float("inf")
    best_w = None
    best_b = None

    for w in np.arange(100, 201, 0.1):
        b = np.mean(y) - w * np.mean(x)
        cost = formula(w, b, x, y)
        if best_cost > cost:
            best_cost = cost
            best_w = w
            best_b = b

    return {"w": best_w, "b": best_b, "cost": best_cost}


# cost function find w (Weight) and b (Bias)
def formula(w, b, x, y):
    m = x.shape[0]
    return np.sum((w * x + b - y) ** 2) / (2 * m)


# cost function graph that have only weight
def cost_function_graph_w(w_input):

    x_train = get_x_train()
    y_train = get_y_train(x_train)

    cost_list = []

    w_list = np.arange(100, 201)

    for w in w_list:
        cost = formula(w, 0, x_train, y_train)
        cost_list.append(cost)

    plt.plot(w_list, cost_list)

    plt.ticklabel_format(style="plain", axis="y")

    j_w = formula(w_input, 0, x_train, y_train)

    plt.scatter(w_input, j_w, c="r")

    plt.title("Square error cost function (W)")
    plt.xlabel("W")
    plt.ylabel("J(w)")

    plt.show()


def main(x_input):
    # house size
    x_train = get_x_train()

    # house price
    y_train = get_y_train(x_train)

    # best w and b
    best_cost = findWeightAndBias(x_train, y_train)

    # priction results
    prediction_value = best_cost["w"] * x_input + best_cost["b"]

    linear = compute_predict_output(best_cost["w"], best_cost["b"], x_train)

    # plot linear
    plt.plot(x_train, linear, c="b", label="Model Prediction")

    # draw x and y line
    plt.plot([x_input, x_input], [0, prediction_value], c="pink")
    plt.plot([0, x_input], [prediction_value, prediction_value], c="pink")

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
        prediction_value,
        s=100,
        c="white",
        edgecolors="black",
        linewidths=1.5,
        label="Y-hat",
    )

    # Set title
    plt.title("Housing Prices Prediction")
    # Set x-aisa
    plt.xlabel("size (m)")
    # Set y-aisa
    plt.ylabel("price ($)")

    plt.legend()
    plt.show()

    print(f"House prediction price: {prediction_value:.2f}$")


# main(555)

# generate cost function w graph
cost_function_graph_w(170)

# %%
