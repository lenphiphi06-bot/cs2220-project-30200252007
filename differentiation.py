
import numpy as np


def forward_difference(f, x, h):
    if h <= 0:
        raise ValueError("Step size h must be positive.")

    return (f(x + h) - f(x)) / h


def central_difference(f, x, h):
    if h <= 0:
        raise ValueError("Step size h must be positive.")

    return (f(x + h) - f(x - h)) / (2 * h)
