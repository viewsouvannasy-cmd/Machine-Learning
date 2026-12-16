import numpy as np


def generate_data(m, seed=42):
    """
    Generate mock house price data.

    Returns:
        X: shape (m, 4) -> [size_sqft, bedrooms, floors, age_years]
        y: shape (m,)   -> price in thousands of dollars
    """
    rng = np.random.default_rng(seed)

    size = rng.integers(600, 3501, size=m)
    bedrooms = np.clip(size // 600 + rng.integers(0, 2, size=m), 1, 6)
    floors = rng.integers(1, 4, size=m)
    age = rng.integers(0, 51, size=m)

    X = np.column_stack([size, bedrooms, floors, age])

    # price = weighted sum of features + bias + noise
    true_w = np.array([0.18, 10, 8, -1.5])
    true_b = 60
    noise = rng.normal(0, 15, size=m)
    y = X @ true_w + true_b + noise

    return X, y.round(1)


X_train, y_train = generate_data(m=100)
