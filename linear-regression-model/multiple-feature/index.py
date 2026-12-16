import numpy as np
import matplotlib.pyplot as plt


from graph import check_gradient_descent, try_learning_rate, try_learning_rate_one_frame
from compute import gradient_descent

iteration = 100
alpha = 0.3
alpha_list = [0.001, 0.003, 0.01, 0.03]
w, b, j_history = gradient_descent(alpha, iteration)

# generate check gradient descent graph
check_gradient_descent(j_history, iteration)

try_learning_rate(alpha_list, iteration)
plt.figure()
try_learning_rate_one_frame(alpha_list, iteration)

plt.legend()
plt.show()
