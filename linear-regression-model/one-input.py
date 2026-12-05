# %%
import matplotlib.pylab as plt
import numpy as np

n = 10

np.random.seed(42)


def main():
    # house size
    x_train = np.random.randint(100, 1000, n)

    # house price
    y_train = randomY(x_train)

    best_cost = findWeightAndBias(x_train, y_train)
    print(best_cost)

    linear = compute_predict_output(best_cost["w"], x_train, best_cost["b"])

    # plot linear
    plt.plot(x_train, linear, c="b", label="Model Prediction")

    # Set plot
    plt.scatter(x_train, y_train, marker="x", c="r", label="Actually Values")
    # Set title
    plt.title("Housing Prices Prediction")
    # Set x-aisa
    plt.xlabel("size (m)")
    # Set y-aisa
    plt.ylabel("price ($)")
    plt.legend()
    plt.show()


# cretae linear line
def compute_predict_output(w, x, b):
    m = x.shape[0]
    f_wb = np.zeros(m)
    for i in range(m):
        f_wb[i] = w * x[i] + b

    return f_wb


# random y_train value depend on x_train
def randomY(x):
    return [i * np.random.randint(100, 200) for i in x]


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


# cost function find w (Weight)
def formula(w, b, x, y):
    m = x.shape[0]
    return np.sum((w * x + b - y) ** 2) / (2 * m)


main()


# %%
