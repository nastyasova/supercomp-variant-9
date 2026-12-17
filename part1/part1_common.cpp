#include "part1_common.hpp"
#include "cpu_run.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

using namespace std;

bool isInsideDomain(double x, double y) {
    return y > 0.0 && x * x + y * y < 1.0;
}

double boundaryValue(double x, double y) {
    return sin(x + y);
}

static double circlePrimitive(double x) {
    x = max(-1.0, min(1.0, x));
    return 0.5 * (x * sqrt(max(0.0, 1.0 - x * x)) + asin(x));
}

double intersectionArea(double xLeft, double xRight,
                        double yBottom, double yTop) {
    double left = max(xLeft, -1.0);
    double right = min(xRight, 1.0);
    double bottom = max(yBottom, 0.0);
    double top = min(yTop, 1.0);

    if (left >= right || bottom >= top) return 0.0;

    double nearestX = 0.0;
    if (left > 0.0) nearestX = left;
    else if (right < 0.0) nearestX = right;
    if (nearestX * nearestX + bottom * bottom >= 1.0) return 0.0;

    double farthestX = max(abs(left), abs(right));
    double rectangleArea = (right - left) * (top - bottom);
    if (farthestX * farthestX + top * top <= 1.0) return rectangleArea;

    double points[6] = {left, right};
    int count = 2;
    double lowerCrossing = sqrt(max(0.0, 1.0 - bottom * bottom));
    double upperCrossing = sqrt(max(0.0, 1.0 - top * top));
    double crossings[4] = {
        -lowerCrossing, lowerCrossing, -upperCrossing, upperCrossing
    };

    for (int k = 0; k < 4; ++k) {
        if (crossings[k] > left && crossings[k] < right) {
            points[count] = crossings[k];
            ++count;
        }
    }
    for (int k = 1; k < count; ++k) {
        double point = points[k];
        int position = k;
        while (position > 0 && points[position - 1] > point) {
            points[position] = points[position - 1];
            --position;
        }
        points[position] = point;
    }

    double area = 0.0;
    for (int k = 0; k < count - 1; ++k) {
        double a = points[k];
        double b = points[k + 1];
        if (a == b) continue;

        double middle = 0.5 * (a + b);
        double arcHeight = sqrt(max(0.0, 1.0 - middle * middle));

        if (arcHeight <= bottom) continue;
        else if (arcHeight >= top) area += (top - bottom) * (b - a);
        else area += circlePrimitive(b) - circlePrimitive(a) - bottom * (b - a);
    }

    return max(0.0, min(rectangleArea, area));
}

double cellFraction(const RectangleMesh& mesh, int i, int j) {
    double left = mesh.x(i) - 0.5 * mesh.hx;
    double right = mesh.x(i) + 0.5 * mesh.hx;
    double bottom = mesh.y(j) - 0.5 * mesh.hy;
    double top = mesh.y(j) + 0.5 * mesh.hy;

    double farthestX = max(abs(left), abs(right));
    if (bottom >= 0.0 && farthestX * farthestX + top * top <= 1.0) return 1.0;

    double area = intersectionArea(left, right, bottom, top);
    return max(0.0, min(1.0, area / (mesh.hx * mesh.hy)));
}

void buildSystem(const RectangleMesh& mesh, DifferenceSystem& equations) {
    buildSystemBlock(mesh, 1, 1, mesh.M - 1, mesh.N - 1,
                     equations.diagonal.data.data(), equations.rightHandSide.data.data());
}

void buildSystemBlock(const RectangleMesh& mesh, int firstI, int firstJ, int nx, int ny,
                      double* diagonal, double* rightHandSide) {
    double inverseHxSquared = 1.0 / (mesh.hx * mesh.hx);
    double inverseHySquared = 1.0 / (mesh.hy * mesh.hy);
    double inverseEpsilonSquared = 1.0 / (mesh.epsilon * mesh.epsilon);

    const auto startedAssembly = cpu_run::profile().start();
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < nx; ++row) {
        int i = firstI + row;
        double x = mesh.x(i);
        for (int col = 0; col < ny; ++col) {
            int j = firstJ + col;
            size_t k = (row + 1LL) * (ny + 2LL) + col + 1;
            double y = mesh.y(j);
            double fraction = cellFraction(mesh, i, j);
            double potential = (1.0 - fraction) * inverseEpsilonSquared;

            diagonal[k] =
                2.0 * inverseHxSquared + 2.0 * inverseHySquared + potential;
            double rightSide = fraction + potential * boundaryValue(x, y);

            if (i == 1) rightSide += inverseHxSquared * boundaryValue(mesh.xLeft, y);
            if (i == mesh.M - 1) rightSide += inverseHxSquared * boundaryValue(mesh.xRight, y);
            if (j == 1) rightSide += inverseHySquared * boundaryValue(x, mesh.yBottom);
            if (j == mesh.N - 1) rightSide += inverseHySquared * boundaryValue(x, mesh.yTop);

            rightHandSide[k] = rightSide;
        }
    }
    cpu_run::profile().add(cpu_run::Assembly, startedAssembly);
}

void applyOperator(const RectangleMesh& mesh, const DifferenceSystem& equations,
                   const GridFunction& input, GridFunction& result) {
    double inverseHxSquared = 1.0 / (mesh.hx * mesh.hx);
    double inverseHySquared = 1.0 / (mesh.hy * mesh.hy);

    const auto startedStencil = cpu_run::profile().start();
    #pragma omp parallel for schedule(static)
    for (int i = 1; i < mesh.M; ++i) {
        for (int j = 1; j < mesh.N; ++j) {
            double value = equations.diagonal(i, j) * input(i, j);

            if (i > 1) value -= inverseHxSquared * input(i - 1, j);
            if (i < mesh.M - 1) value -= inverseHxSquared * input(i + 1, j);
            if (j > 1) value -= inverseHySquared * input(i, j - 1);
            if (j < mesh.N - 1) value -= inverseHySquared * input(i, j + 1);

            result(i, j) = value;
        }
    }

    for (int i = 0; i <= mesh.M; ++i) {
        result(i, 0) = 0.0;
        result(i, mesh.N) = 0.0;
    }
    for (int j = 0; j <= mesh.N; ++j) {
        result(0, j) = 0.0;
        result(mesh.M, j) = 0.0;
    }
    cpu_run::profile().add(cpu_run::Stencil, startedStencil);
}

double scalarProduct(const RectangleMesh& mesh,
                     const GridFunction& first, const GridFunction& second) {
    double sum = 0.0;
    const auto startedProducts = cpu_run::profile().start();
    #pragma omp parallel for schedule(static) reduction(+:sum)
    for (int i = 1; i < mesh.M; ++i) {
        for (int j = 1; j < mesh.N; ++j) {
            sum += first(i, j) * second(i, j);
        }
    }
    cpu_run::profile().add(cpu_run::Products, startedProducts);
    return mesh.hx * mesh.hy * sum;
}

double functionNorm(const RectangleMesh& mesh, const GridFunction& values) {
    return sqrt(scalarProduct(mesh, values, values));
}

void applyPreconditioner(const RectangleMesh& mesh, const DifferenceSystem& equations,
                        const GridFunction& residual, GridFunction& preconditioned) {
    const auto startedPrecondition = cpu_run::profile().start();
    #pragma omp parallel for schedule(static)
    for (int i = 1; i < mesh.M; ++i) {
        for (int j = 1; j < mesh.N; ++j) {
            preconditioned(i, j) = residual(i, j) / equations.diagonal(i, j);
        }
    }
    cpu_run::profile().add(cpu_run::Precondition, startedPrecondition);
}

static void calculateResidual(const RectangleMesh& mesh, const DifferenceSystem& equations,
                              const GridFunction& solution, GridFunction& residual) {
    applyOperator(mesh, equations, solution, residual);
    const auto startedResidual = cpu_run::profile().start();
    #pragma omp parallel for schedule(static)
    for (int i = 1; i < mesh.M; ++i) {
        for (int j = 1; j < mesh.N; ++j) {
            residual(i, j) = equations.rightHandSide(i, j) - residual(i, j);
        }
    }
    cpu_run::profile().add(cpu_run::Residual, startedResidual);
}

static double functionalValue(const RectangleMesh& mesh, const DifferenceSystem& equations,
                              const GridFunction& solution, const GridFunction& residual) {
    double sum = 0.0;
    const auto startedFunctional = cpu_run::profile().start();
    #pragma omp parallel for schedule(static) reduction(+:sum)
    for (int i = 1; i < mesh.M; ++i) {
        for (int j = 1; j < mesh.N; ++j) {
            sum += (equations.rightHandSide(i, j) + residual(i, j)) * solution(i, j);
        }
    }
    cpu_run::profile().add(cpu_run::Functional, startedFunctional);
    return -0.5 * mesh.hx * mesh.hy * sum;
}

static bool residualAtRoundoff(const RectangleMesh& mesh, const DifferenceSystem& equations,
                               const GridFunction& solution, const GridFunction& residual) {
    double ax = 1.0 / (mesh.hx * mesh.hx);
    double ay = 1.0 / (mesh.hy * mesh.hy);
    double roundingFactor = 32.0 * numeric_limits<double>::epsilon();
    int allRowsAccurate = 1;
    const auto startedRoundoff = cpu_run::profile().start();
    #pragma omp parallel for schedule(static) reduction(&:allRowsAccurate)
    for (int i = 1; i < mesh.M; ++i) {
        for (int j = 1; j < mesh.N; ++j) {
            double scale = abs(equations.rightHandSide(i, j))
                         + abs(equations.diagonal(i, j) * solution(i, j));
            if (i > 1) scale += ax * abs(solution(i - 1, j));
            if (i < mesh.M - 1) scale += ax * abs(solution(i + 1, j));
            if (j > 1) scale += ay * abs(solution(i, j - 1));
            if (j < mesh.N - 1) scale += ay * abs(solution(i, j + 1));
            if (!isfinite(scale) || !isfinite(residual(i, j)) || abs(residual(i, j)) > roundingFactor * scale) allRowsAccurate = 0;
        }
    }
    cpu_run::profile().add(cpu_run::Roundoff, startedRoundoff);
    return allRowsAccurate != 0;
}

IterationResult solveConjugateGradient(const RectangleMesh& mesh,
                                      const DifferenceSystem& equations,
                                      GridFunction& solution, double tolerance,
                                      long long iterationLimit) {
    if (!isfinite(tolerance) || tolerance <= 0.0 || iterationLimit < 0) throw invalid_argument("Invalid parameters");
    if (iterationLimit == 0) iterationLimit = mesh.innerNodeCount();
    iterationLimit = min(iterationLimit, mesh.innerNodeCount());

    GridFunction residual(mesh);
    GridFunction preconditioned(mesh);
    GridFunction direction(mesh);
    GridFunction operatorDirection(mesh);
    GridFunction candidate(mesh);
    long long iterations = 0;
    long long restarts = 0;
    double lastChange = 0.0;

    calculateResidual(mesh, equations, solution, residual);
    double residualLength = functionNorm(mesh, residual);
    double currentFunctional = functionalValue(mesh, equations, solution, residual);
    if (!isfinite(residualLength) || !isfinite(currentFunctional)) throw runtime_error("Solver error");
    bool converged = residualLength == 0.0;
    applyPreconditioner(mesh, equations, residual, preconditioned);
    const auto startedCopy = cpu_run::profile().start();
    direction.data = preconditioned.data;
    cpu_run::profile().add(cpu_run::DirectionCopy, startedCopy);
    double rho = scalarProduct(mesh, residual, preconditioned);

    while (!converged && iterations < iterationLimit) {
        applyOperator(mesh, equations, direction, operatorDirection);
        double denominator = scalarProduct(mesh, direction, operatorDirection);
        if (!isfinite(rho) || rho <= 0.0 || !isfinite(denominator) || denominator <= 0.0) throw runtime_error("Solver error");
        double alpha = rho / denominator;
        double change = abs(alpha) * functionNorm(mesh, direction);
        if (!isfinite(alpha) || !isfinite(change)) throw runtime_error("Solver error");

        ++iterations;
        const auto startedStep = cpu_run::profile().start();
        #pragma omp parallel for schedule(static)
        for (int i = 1; i < mesh.M; ++i) {
            for (int j = 1; j < mesh.N; ++j) {
                candidate(i, j) = solution(i, j) + alpha * direction(i, j);
                residual(i, j) -= alpha * operatorDirection(i, j);
            }
        }

        cpu_run::profile().add(cpu_run::Step, startedStep);
        double nextFunctional = functionalValue(mesh, equations, candidate, residual);
        if (!isfinite(nextFunctional)) throw runtime_error("Solver error");
        double functionalAllowance = 1e-12 * max(1.0, abs(currentFunctional));
        if (nextFunctional > currentFunctional + functionalAllowance) {
            ++restarts;
            calculateResidual(mesh, equations, solution, residual);
            currentFunctional = functionalValue(mesh, equations, solution, residual);
            applyPreconditioner(mesh, equations, residual, preconditioned);
            const auto startedCopy = cpu_run::profile().start();
            direction.data = preconditioned.data;
            cpu_run::profile().add(cpu_run::DirectionCopy, startedCopy);
            rho = scalarProduct(mesh, residual, preconditioned);
            continue;
        }

        solution.data.swap(candidate.data);
        currentFunctional = nextFunctional;
        lastChange = change;
        if (change < tolerance) {
            converged = true;
            break;
        }

        if (functionNorm(mesh, residual) == 0.0) {
            calculateResidual(mesh, equations, solution, residual);
            if (residualAtRoundoff(mesh, equations, solution, residual)) {
                converged = true;
                break;
            }
            ++restarts;
            currentFunctional = functionalValue(mesh, equations, solution, residual);
            applyPreconditioner(mesh, equations, residual, preconditioned);
            const auto startedCopy = cpu_run::profile().start();
            direction.data = preconditioned.data;
            cpu_run::profile().add(cpu_run::DirectionCopy, startedCopy);
            rho = scalarProduct(mesh, residual, preconditioned);
            continue;
        }

        applyPreconditioner(mesh, equations, residual, preconditioned);
        double nextRho = scalarProduct(mesh, residual, preconditioned);
        double beta = nextRho / rho;
        if (!isfinite(nextRho) || nextRho <= 0.0 || !isfinite(beta)) throw runtime_error("Solver error");
        const auto startedDirection = cpu_run::profile().start();
        #pragma omp parallel for schedule(static)
        for (int i = 1; i < mesh.M; ++i) {
            for (int j = 1; j < mesh.N; ++j) {
                direction(i, j) = preconditioned(i, j) + beta * direction(i, j);
            }
        }
        cpu_run::profile().add(cpu_run::Direction, startedDirection);
        rho = nextRho;
    }

    calculateResidual(mesh, equations, solution, residual);
    double residualNorm = functionNorm(mesh, residual);
    if (!isfinite(residualNorm)) throw runtime_error("Solver error");
    if (!converged && iterations == iterationLimit) converged = residualAtRoundoff(mesh, equations, solution, residual);
    return {converged, iterations, restarts, lastChange, residualNorm};
}

int readIntervalCount(const string& text) {
    istringstream input(text);
    int value = 0;
    if (!(input >> value) || !input.eof() || value < 2) throw invalid_argument("Invalid grid");
    return value;
}

int readThreadCount(const string& text) {
    istringstream input(text);
    int value = 0;
    if (!(input >> value) || !input.eof() || value < 1) throw invalid_argument("Invalid threads");
    return value;
}

double readTolerance(const string& text) {
    istringstream input(text);
    double value = 0.0;
    if (!(input >> value) || !input.eof() || !isfinite(value) || value <= 0.0) throw invalid_argument("Invalid tolerance");
    return value;
}

void saveSolution(const RectangleMesh& mesh, const GridFunction& solution,
                  const string& filename) {
    ofstream output(filename);
    if (!output) throw runtime_error("File error");
    output << setprecision(17);
    output << "# x y value\n";
    for (int i = 0; i <= mesh.M; ++i) {
        for (int j = 0; j <= mesh.N; ++j) {
            double x = mesh.x(i);
            double y = mesh.y(j);
            double value = (i == 0 || i == mesh.M || j == 0 || j == mesh.N)
                ? boundaryValue(x, y) : solution(i, j);
            output << x << ' ' << y << ' ' << value << '\n';
        }
        output << '\n';
    }
    output.close();
    if (!output) throw runtime_error("File error");
}
