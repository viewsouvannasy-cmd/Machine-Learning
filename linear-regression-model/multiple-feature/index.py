import numpy as np
import matplotlib.pyplot as plt


from graph import (
    check_gradient_descent,
    try_learning_rate,
    try_learning_rate_one_frame,
    feature_target_scatter,
)
from compute import predict

iteration = 12
alpha = 0.3
alpha_list = [0.001, 0.003, 0.01, 0.03]


prediction_value = predict([2000, 2, 1, 30], alpha, iteration)
print(f"{prediction_value:.2f} $")

plt.show()
