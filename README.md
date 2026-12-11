# Gradient descent algorithm

Console program that minimizes a function of two variables and prints every step.

## Gradient descent

The gradient points to where the function grows fastest. To minimize, each iteration moves the other way.

In this program the step size is not fixed. SymPy differentiates `f` and solves an exact line search: the step size that reduces `f` the most along that line. Each row of the table shows the step number, the point `(x, y)`, the value of `f`, the gradient vector, and the step size. The run stops when `f` drops below `0.01` or after 9 iterations.

## Stack

- Python 3.12
- SymPy 1.14, for the symbolic derivative and the exact line search

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py --x 3 --y 1
```

`--x` and `--y` are the starting point. If you omit either or both, the program asks for the missing value. With `x = 3` and `y = 1` it stops on the tolerance before 9 iterations. The minimum of this function is at `(2, 1)`.

## Output

`python main.py --x 3 --y 1` prints the function, the iteration table, and the reason it stopped. The program text is in Spanish:

```text
------------------------------------------
Aplicando el Metodo del Gradiente Descendente
----------------------------------------------

Dada la funcion f(x)

f(x) = (x - 2)**4 + (x - 2*y)**2

  K        Punto (X)          F(x)         Vector Gradiente      Ratio Aprendizaje
------ ------------------ ------------ ------------------------ --------------------
  1      (3.000, 1.000)      2.000         (6.000, -4.000)             -0.080
  2      (2.520, 1.320)      0.088          (0.321, 0.482)             -0.305
  3      (2.422, 1.173)      0.037         (0.451, -0.301)             -0.113
  4      (2.371, 1.207)      0.021          (0.117, 0.175)             -0.343
  5      (2.331, 1.147)      0.013         (0.218, -0.145)             -0.119
  6      (2.305, 1.165)      0.009          (0.065, 0.097)             -0.360

Parada por tolerancia de f(x).
```
