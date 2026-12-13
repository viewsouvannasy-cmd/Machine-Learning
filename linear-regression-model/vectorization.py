import numpy as np
import time


def time_spend(size):
    data = np.arange(size)
    print(f"Data size: {size}")

    # without vectorization
    no_vector_time_tic = time.time()
    no_vector = []
    for i in data:
        no_vector.append(i**2)
    no_vector_time_toc = time.time()

    print(
        f"Without vectorization: {1000*(no_vector_time_toc - no_vector_time_tic):.4f} ms"
    )

    # with vectorization
    has_vector_time_tic = time.time()
    has_vector = data**2
    has_vector_time_toc = time.time()

    print(
        f"With vectorization: {1000*(has_vector_time_toc - has_vector_time_tic):.4f} ms"
    )


def my_dot(w, x):
    dot = 0
    for j in range(len(x)):
        dot += w[j] * x[j]

    return dot


def compare_dot():
    w = np.random.rand(10000000)
    x = np.random.rand(10000000)

    tic = time.time()
    dot = my_dot(w, x)
    toc = time.time()
    print(f"Without vectorization: {dot:.2f}\ntime: {1000*(toc- tic):.4f} ms\n")

    tic = time.time()
    dot = np.dot(w, x)
    toc = time.time()
    print(f"With vectorization: {dot:.2f}\ntime: {1000*(toc- tic):.4f} ms")


compare_dot()
