import numpy as np

def bisection_method(
    f, a, b,
    f_tol=1e-6,
    x_tol=1e-14,
    max_iter=10000
):
    a = float(a)
    b = float(b)

    if a >= b:
        raise ValueError("Require a < b.")

    fa = f(a)
    fb = f(b)

    if fa * fb > 0:
        raise ValueError(
            "The function must have opposite signs at a and b."
        )

    for iteration in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)

        if abs(fc) < f_tol or abs(b - a) < x_tol:
            return c, iteration

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

    raise RuntimeError("Bisection method did not converge.")

def secant_method(f, x0, x1, tol=1e-10, max_iter=10000):
    x0 = float(x0)
    x1 = float(x1)

    for iteration in range(1, max_iter + 1):
        f0 = f(x0)
        f1 = f(x1)

        denominator = f1 - f0

        if np.isclose(denominator, 0.0):
            raise ValueError("Secant denominator is zero.")

        x2 = x1 - f1 * (x1 - x0) / denominator

        if abs(x2 - x1) < tol or abs(f(x2)) < tol:
            return x2, iteration

        x0, x1 = x1, x2

    raise RuntimeError("Secant method did not converge.")


def newton_raphson_method(f, df, x0, tol=1e-10, max_iter=10000):
    x = float(x0)

    for iteration in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)

        if np.isclose(dfx, 0.0):
            raise ValueError("Derivative is zero.")

        x_new = x - fx / dfx

        if abs(x_new - x) < tol or abs(f(x_new)) < tol:
            return x_new, iteration

        x = x_new

    raise RuntimeError("Newton-Raphson method did not converge.")

class RootFindingSuite:
    """Object-oriented interface for custom nonlinear root-finding methods."""

    def __init__(self, tol=1e-10, max_iter=10000):
        self.tol = tol
        self.max_iter = max_iter

    def bisection(self, f, a, b, f_tol=1e-6, x_tol=1e-14, max_iter=None):
        return bisection_method(
            f, a, b, f_tol=f_tol, x_tol=x_tol,
            max_iter=self.max_iter if max_iter is None else max_iter,
        )

    def secant(self, f, x0, x1, tol=None, max_iter=None):
        return secant_method(
            f, x0, x1,
            tol=self.tol if tol is None else tol,
            max_iter=self.max_iter if max_iter is None else max_iter,
        )

    def newton_raphson(self, f, df, x0, tol=None, max_iter=None):
        return newton_raphson_method(
            f, df, x0,
            tol=self.tol if tol is None else tol,
            max_iter=self.max_iter if max_iter is None else max_iter,
        )