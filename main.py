"""Punto de entrada: recibe el punto inicial por parámetros o lo pide, y ejecuta el descenso."""

import argparse

import sympy as sy

from gradient_descent import DescentResult, GradientDescent


def f(x, y):
    """Función objetivo f(x, y)."""
    return ((x - 2) ** 4) + (x - 2 * y) ** 2


class Application:
    def __init__(self):
        self.x = sy.Symbol("x")
        self.y = sy.Symbol("y")
        self.config = {}
        self.x_ini = 0
        self.y_ini = 0

    def run(self, x_ini: float | None = None, y_ini: float | None = None):
        self.input_values(x_ini, y_ini)
        self.set_config()
        self.run_gradient()

    def input_values(self, x_ini: float | None, y_ini: float | None):
        if x_ini is None or y_ini is None:
            print()
            print(" Aplicacion del metodo de la Gradiente Descendente")
            print("-" * 52)
            print()
            print("Ingresar el Punto de Inicio")
        self.x_ini = float(input("x: ")) if x_ini is None else x_ini
        self.y_ini = float(input("y: ")) if y_ini is None else y_ini

    def set_config(self):
        self.config["rounding"] = 3
        self.config["min_value_fx"] = 0.01
        self.config["max_iterations"] = 9
        self.config["x_ini"] = self.x_ini
        self.config["y_ini"] = self.y_ini

    def run_gradient(self):
        gd = GradientDescent(self.x, self.y, f(self.x, self.y), self.config)
        self.show_result(gd.run())

    def show_result(self, result: DescentResult) -> None:
        digits = int(self.config["rounding"])
        print()
        print("-" * 42)
        print("Aplicando el Metodo del Gradiente Descendente")
        print("-" * 46)
        print()
        print("Dada la funcion f(x)")
        print(f"\nf(x) = {sy.simplify(result.function)}")
        print()
        row = "{:^6} {:^18} {:^12} {:^24} {:^20}"
        print(row.format("K", "Punto (X)", "F(x)", "Vector Gradiente", "Ratio Aprendizaje"))
        print(row.format("-" * 6, "-" * 18, "-" * 12, "-" * 24, "-" * 20))
        for k, step in enumerate(result.iterations, start=1):
            point = f"({step.point[0]:.{digits}f}, {step.point[1]:.{digits}f})"
            gradient = f"({step.gradient[0]:.{digits}f}, {step.gradient[1]:.{digits}f})"
            print(row.format(
                str(k),
                point,
                f"{step.value:.{digits}f}",
                gradient,
                f"{step.alpha:.{digits}f}",
            ))
        reasons = {
            "tolerance": "tolerancia de f(x)",
            "max_iterations": "máximo de iteraciones",
            "undefined_step": "paso no definido",
        }
        print(f"\nParada por {reasons[result.stopped_by]}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Descenso de gradiente desde un punto inicial (x, y)."
    )
    parser.add_argument("--x", type=float, help="Coordenada inicial x")
    parser.add_argument("--y", type=float, help="Coordenada inicial y")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        args = parse_args()
        app = Application()
        app.run(args.x, args.y)
    except ValueError as err:
        print("Exception: ", err)
