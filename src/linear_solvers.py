
import numpy as np


def gaussian_elimination(A, b):
    A = np.array(A, dtype=float).copy()
    b = np.array(b, dtype=float).copy()

    n = len(b)

    if A.shape != (n, n):
        raise ValueError("A must be a square matrix.")

    # Forward elimination with partial pivoting
    for i in range(n):
        pivot_row = i + np.argmax(np.abs(A[i:, i]))

        if np.isclose(A[pivot_row, i], 0.0):
            raise ValueError("Matrix is singular.")

        A[[i, pivot_row]] = A[[pivot_row, i]]
        b[[i, pivot_row]] = b[[pivot_row, i]]

        for j in range(i + 1, n):
            factor = A[j, i] / A[i, i]
            A[j, i:] -= factor * A[i, i:]
            b[j] -= factor * b[i]

    # Back substitution
    x = np.zeros(n)

    for i in range(n - 1, -1, -1):
        x[i] = (
            b[i] - np.dot(A[i, i + 1:], x[i + 1:])
        ) / A[i, i]

    return x


def lu_decomposition(A):
    A = np.array(A, dtype=float)

    n = A.shape[0]

    if A.shape != (n, n):
        raise ValueError("A must be a square matrix.")

    L = np.eye(n)
    U = A.copy()

    for i in range(n):
        if np.isclose(U[i, i], 0.0):
            raise ValueError("Zero pivot encountered.")

        for j in range(i + 1, n):
            factor = U[j, i] / U[i, i]

            L[j, i] = factor
            U[j, i:] -= factor * U[i, i:]

    return L, U


def jacobi_method(A, b, x0=None, tol=1e-10, max_iter=10000):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    n = len(b)

    if A.shape != (n, n):
        raise ValueError("A must be a square matrix.")

    if np.any(np.isclose(np.diag(A), 0.0)):
        raise ValueError("Matrix diagonal contains zero.")

    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)

    if x.shape != (n,):
        raise ValueError("Initial guess must have n elements.")

    D = np.diag(A)
    R = A - np.diagflat(D)

    for iteration in range(1, max_iter + 1):
        x_new = (b - np.dot(R, x)) / D

        if np.linalg.norm(x_new - x, ord=np.inf) < tol:
            return x_new, iteration

        x = x_new

    raise RuntimeError("Jacobi method did not converge.")


def gauss_seidel_method(A, b, x0=None, omega=1.0,
                        tol=1e-10, max_iter=10000):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    n = len(b)

    if A.shape != (n, n):
        raise ValueError("A must be a square matrix.")

    if np.any(np.isclose(np.diag(A), 0.0)):
        raise ValueError("Matrix diagonal contains zero.")

    if not (0 < omega < 2):
        raise ValueError("SOR parameter omega must be between 0 and 2.")

    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)

    if x.shape != (n,):
        raise ValueError("Initial guess must have n elements.")

    for iteration in range(1, max_iter + 1):
        x_old = x.copy()

        for i in range(n):
            sigma = np.dot(A[i, :i], x[:i]) + np.dot(
                A[i, i + 1:], x_old[i + 1:]
            )

            x_gs = (b[i] - sigma) / A[i, i]

            x[i] = (1 - omega) * x_old[i] + omega * x_gs

        if np.linalg.norm(x - x_old, ord=np.inf) < tol:
            return x, iteration

    raise RuntimeError("Gauss-Seidel/SOR method did not converge.")

class LinearSolverSuite:
    """Object-oriented interface for the custom direct and iterative solvers."""

    def __init__(self, tol=1e-10, max_iter=10000):
        self.tol = tol
        self.max_iter = max_iter

    def gaussian_elimination(self, A, b):
        return gaussian_elimination(A, b)

    def lu_decomposition(self, A):
        return lu_decomposition(A)

    def jacobi(self, A, b, x0=None, tol=None, max_iter=None):
        return jacobi_method(
            A, b, x0=x0,
            tol=self.tol if tol is None else tol,
            max_iter=self.max_iter if max_iter is None else max_iter,
        )

    def gauss_seidel(self, A, b, x0=None, tol=None, max_iter=None):
        return gauss_seidel_method(
            A, b, x0=x0, omega=1.0,
            tol=self.tol if tol is None else tol,
            max_iter=self.max_iter if max_iter is None else max_iter,
        )

    def sor(self, A, b, omega=1.2, x0=None, tol=None, max_iter=None):
        return gauss_seidel_method(
            A, b, x0=x0, omega=omega,
            tol=self.tol if tol is None else tol,
            max_iter=self.max_iter if max_iter is None else max_iter,
        )

