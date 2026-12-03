
import numpy as np


def forward_difference(f, x, h):
    if h <= 0:
        raise ValueError("Step size h must be positive.")

    return (f(x + h) - f(x)) / h


def central_difference(f, x, h):
    if h <= 0:
        raise ValueError("Step size h must be positive.")

    return (f(x + h) - f(x - h)) / (2 * h)

class ErrorAnalyzer:
    """Finite-difference and step-size error analysis utilities."""

    def forward_difference(self, f, x, h):
        return forward_difference(f, x, h)

    def central_difference(self, f, x, h):
        return central_difference(f, x, h)

    def step_size_sweep(self, f, exact_derivative, x, step_sizes, method="central"):
        """Return step sizes, approximations, and absolute errors for an h-sweep."""
        import numpy as np

        derivative = self.central_difference if method == "central" else self.forward_difference
        if method not in ("central", "forward"):
            raise ValueError("method must be 'central' or 'forward'.")

        h_values = np.asarray(step_sizes, dtype=float)
        if h_values.ndim != 1 or np.any(h_values <= 0):
            raise ValueError("step_sizes must be a one-dimensional array of positive values.")

        exact_value = exact_derivative(x)
        approximations = np.array([derivative(f, x, h) for h in h_values])
        absolute_errors = np.abs(approximations - exact_value)
        return {
            "step_sizes": h_values,
            "approximations": approximations,
            "absolute_errors": absolute_errors,
        }

