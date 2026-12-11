"""Descenso de gradiente con búsqueda exacta de línea para una función de dos variables."""

from dataclasses import dataclass

import sympy as sy


@dataclass(frozen=True)
class Iteration:
    point: tuple[float, float]
    value: float
    gradient: tuple[float, float]
    alpha: float


@dataclass(frozen=True)
class DescentResult:
    function: sy.Expr
    iterations: list[Iteration]
    stopped_by: str


class GradientDescent:
    """Itera con la regla x <- x + α ∇f hasta la tolerancia o el máximo de pasos."""

    def __init__(
        self,
        x: sy.Symbol,
        y: sy.Symbol,
        fx: sy.Expr,
        options: dict[str, float | int],
    ):
        self.x = x
        self.y = y
        self.fx = fx
        self.options = options

    def run(self) -> DescentResult:
        min_value = float(self._option("min_value_fx", 0.05))
        max_iterations = int(self._option("max_iterations", 9))
        x_i = float(self._option("x_ini", 0))
        y_i = float(self._option("y_ini", 0))
        dx = sy.diff(self.fx, self.x)
        dy = sy.diff(self.fx, self.y)

        iterations: list[Iteration] = []
        stopped_by = "max_iterations"
        for _ in range(max_iterations):
            value = self._eval(self.fx, x_i, y_i)
            x_grad = self._eval(dx, x_i, y_i)
            y_grad = self._eval(dy, x_i, y_i)
            alpha = self._exact_alpha(x_i, y_i, x_grad, y_grad)
            if alpha is None:
                iterations.append(Iteration((x_i, y_i), value, (x_grad, y_grad), float("nan")))
                stopped_by = "undefined_step"
                break
            iterations.append(Iteration((x_i, y_i), value, (x_grad, y_grad), alpha))
            if value <= min_value:
                stopped_by = "tolerance"
                break
            x_i = x_i + x_grad * alpha
            y_i = y_i + y_grad * alpha
        return DescentResult(self.fx, iterations, stopped_by)

    def _option(self, key: str, default: float | int) -> float | int:
        if key not in self.options or self.options[key] is None:
            return default
        return self.options[key]

    def _eval(self, expr: sy.Expr, x_i: float, y_i: float) -> float:
        return float(expr.subs({self.x: x_i, self.y: y_i}).evalf())

    def _exact_alpha(
        self,
        x_i: float,
        y_i: float,
        x_grad: float,
        y_grad: float,
    ) -> float | None:
        """α que anula la derivada de f a lo largo de (x, y) + a ∇f."""
        a = sy.Symbol("a")
        line = self.fx.subs({
            self.x: x_i + x_grad * a,
            self.y: y_i + y_grad * a,
        })
        roots = sy.solve(sy.diff(line, a), a)
        for root in roots:
            numeric = complex(sy.N(root))
            if abs(numeric.imag) < 1e-10:
                return float(numeric.real)
        return None
