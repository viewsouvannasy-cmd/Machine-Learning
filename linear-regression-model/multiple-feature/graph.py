import matplotlib.pyplot as plt
import numpy as np


def learning_curve_graph(cost_j, num_iters):

    list_iters = np.arange(0, num_iters)

    plt.plot(list_iters, cost_j)
    plt.title("Learning curve")
    plt.xlabel("#iteration")
    plt.ylabel("j(w(vector),b)")
