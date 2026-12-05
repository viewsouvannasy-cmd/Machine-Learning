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

    w = findBestWeight(x_train, y_train)
    b = 0

    linear = compute_predict_output(w, x_train, b)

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


# cost function find w (Weight)
def findWeight(w, x, y):
    cost_sum = 0

    m = x.shape[0]
    for i in range(m):
        f_w = w * x[i] + 0
        cost = (f_w - y[i]) ** 2
        cost_sum += cost

    return cost_sum / (m * 2)


# find best cost function
def findBestWeight(x, y):
    base = 100
    bestWeight = {"w": 0, "cost": 0}

    for i in range(101):
        cost = findWeight(base, x, y)

        if bestWeight["cost"] == 0:
            bestWeight["cost"] = cost
            bestWeight["w"] = base
        else:
            if bestWeight["cost"] > cost:
                bestWeight["cost"] = cost
                bestWeight["w"] = base

        print(f"Weight {base}: {cost}")
        base += 1

    return bestWeight["w"]


main()


# %%
