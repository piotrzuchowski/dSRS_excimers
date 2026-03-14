#!/usr/bin/env python3
"""
Generic MINRES wrapper for symmetric linear systems.

The caller provides:
- a matrix-vector product callback
- a right-hand side vector
- optionally an initial guess and a preconditioner callback
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.sparse.linalg import LinearOperator, minres as scipy_minres


MatVec = Callable[[np.ndarray], np.ndarray]
Preconditioner = Callable[[np.ndarray], np.ndarray]


@dataclass
class MinresResult:
    x: np.ndarray
    converged: bool
    iterations: int
    residual_norm: float
    residual_history: list[float]
    info: int


def minres(
    matvec: MatVec,
    rhs: np.ndarray,
    x0: np.ndarray | None = None,
    tol: float = 1e-8,
    maxiter: int | None = None,
    M: Preconditioner | None = None,
    callback: Callable[[int, np.ndarray, float], None] | None = None,
) -> MinresResult:
    """
    Solve A x = rhs using SciPy's MINRES with a matrix-free operator.

    Parameters
    ----------
    matvec
        Function implementing y = A x.
    rhs
        Right-hand side vector.
    x0
        Initial guess. Defaults to zero.
    tol
        Relative tolerance passed to MINRES.
    maxiter
        Maximum number of iterations.
    M
        Optional left-preconditioner callback implementing z = M^{-1} r.
    callback
        Optional callback(iteration, x, residual_norm).
    """
    b = np.asarray(rhs, dtype=float)
    n = b.size
    residual_history: list[float] = []
    iteration = 0
    current_x = np.zeros_like(b) if x0 is None else np.asarray(x0, dtype=float).copy()

    a_op = LinearOperator((n, n), matvec=lambda x: np.asarray(matvec(x), dtype=float), dtype=float)

    m_op = None
    if M is not None:
        m_op = LinearOperator((n, n), matvec=lambda x: np.asarray(M(x), dtype=float), dtype=float)

    def scipy_callback(xk: np.ndarray):
        nonlocal iteration, current_x
        iteration += 1
        current_x = np.asarray(xk, dtype=float).copy()
        residual = b - a_op.matvec(current_x)
        residual_norm = float(np.linalg.norm(residual))
        residual_history.append(residual_norm)
        if callback is not None:
            callback(iteration, current_x, residual_norm)

    x, info = scipy_minres(
        a_op,
        b,
        x0=x0,
        rtol=tol,
        maxiter=maxiter,
        M=m_op,
        callback=scipy_callback,
        show=False,
    )

    x = np.asarray(x, dtype=float)
    if not residual_history:
        residual_history.append(float(np.linalg.norm(b - a_op.matvec(x))))
    residual_norm = residual_history[-1]
    converged = info == 0
    iterations = iteration if iteration > 0 else 0

    return MinresResult(
        x=x,
        converged=converged,
        iterations=iterations,
        residual_norm=residual_norm,
        residual_history=residual_history,
        info=info,
    )


def _demo():
    a = np.array(
        [
            [4.0, 1.0, 0.0],
            [1.0, 3.0, -1.0],
            [0.0, -1.0, 2.0],
        ]
    )
    b = np.array([1.0, 2.0, 3.0])
    result = minres(lambda x: a @ x, b, tol=1e-12, maxiter=50)
    print("Converged:", result.converged)
    print("Iterations:", result.iterations)
    print("Residual norm:", result.residual_norm)
    print("x =", result.x)
    print("Reference =", np.linalg.solve(a, b))


if __name__ == "__main__":
    _demo()
