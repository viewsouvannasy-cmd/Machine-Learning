import matplotlib.pyplot as plt


def learning_curve(cost_j, num_iters):

    plt.scatter(num_iters, cost_j)
    plt.title("Learning curve")
