
import numpy as np


def lagrange_interpolation(x_data, y_data, x):
    x_data = np.asarray(x_data, dtype=float)
    y_data = np.asarray(y_data, dtype=float)

    if x_data.ndim != 1 or y_data.ndim != 1:
        raise ValueError("Input data must be one-dimensional.")

    if len(x_data) != len(y_data):
        raise ValueError("x_data and y_data must have the same length.")

    if len(np.unique(x_data)) != len(x_data):
        raise ValueError("x_data must contain distinct values.")

    n = len(x_data)
    result = 0.0

    for i in range(n):
        term = y_data[i]

        for j in range(n):
            if i != j:
                term *= (x - x_data[j]) / (x_data[i] - x_data[j])

        result += term

    return result


def newton_divided_differences(x_data, y_data):
    x_data = np.asarray(x_data, dtype=float)
    y_data = np.asarray(y_data, dtype=float)

    if x_data.ndim != 1 or y_data.ndim != 1:
        raise ValueError("Input data must be one-dimensional.")

    if len(x_data) != len(y_data):
        raise ValueError("x_data and y_data must have the same length.")

    if len(np.unique(x_data)) != len(x_data):
        raise ValueError("x_data must contain distinct values.")

    n = len(x_data)
    coefficients = y_data.copy()

    for j in range(1, n):
        coefficients[j:n] = (
            coefficients[j:n] - coefficients[j - 1:n - 1]
        ) / (x_data[j:n] - x_data[0:n - j])

    return coefficients


def newton_interpolation(x_data, coefficients, x):
    x_data = np.asarray(x_data, dtype=float)
    coefficients = np.asarray(coefficients, dtype=float)

    if x_data.ndim != 1 or coefficients.ndim != 1:
        raise ValueError("Input data must be one-dimensional.")

    if len(x_data) != len(coefficients):
        raise ValueError("Data and coefficients must have the same length.")

    result = coefficients[-1]

    for i in range(len(coefficients) - 2, -1, -1):
        result = coefficients[i] + (x - x_data[i]) * result

    return result

class Interpolator:
    """Object-oriented interface for polynomial interpolation methods."""

    def lagrange(self, x_data, y_data, x):
        return lagrange_interpolation(x_data, y_data, x)

    def newton_divided_differences(self, x_data, y_data):
        return newton_divided_differences(x_data, y_data)

    def newton(self, x_data, coefficients, x):
        return newton_interpolation(x_data, coefficients, x)

