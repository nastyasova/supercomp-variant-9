#ifndef PART1_COMMON_HPP
#define PART1_COMMON_HPP

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

struct RectangleMesh {
    int M;
    int N;

    double xLeft = -1.1;
    double xRight = 1.1;
    double yBottom = -0.1;
    double yTop = 1.1;

    double hx;
    double hy;
    double h;
    double epsilon;

    RectangleMesh(int intervalsX, int intervalsY)
        : M(intervalsX), N(intervalsY) {
        if (M < 2 || N < 2) throw invalid_argument("Invalid grid");

        hx = (xRight - xLeft) / M;
        hy = (yTop - yBottom) / N;
        h = max(hx, hy);
        epsilon = h * h;
    }

    double x(int i) const {
        return xLeft + i * hx;
    }

    double y(int j) const {
        return yBottom + j * hy;
    }

    long long nodeCount() const {
        return (M + 1LL) * (N + 1LL);
    }

    long long innerNodeCount() const {
        return (M - 1LL) * (N - 1LL);
    }
};

struct GridFunction {
    long long rowLength;
    vector<double> data;

    GridFunction(const RectangleMesh& mesh, double initialValue = 0.0)
        : rowLength(mesh.N + 1LL),
          data(mesh.nodeCount(), initialValue) {}

    double& operator()(int i, int j) {
        return data[i * rowLength + j];
    }

    const double& operator()(int i, int j) const {
        return data[i * rowLength + j];
    }
};

bool isInsideDomain(double x, double y);

double boundaryValue(double x, double y);

double intersectionArea(double xLeft, double xRight,
                        double yBottom, double yTop);

double cellFraction(const RectangleMesh& mesh, int i, int j);

struct DifferenceSystem {
    GridFunction diagonal;
    GridFunction rightHandSide;

    DifferenceSystem(const RectangleMesh& mesh)
        : diagonal(mesh), rightHandSide(mesh) {}
};

void buildSystem(const RectangleMesh& mesh, DifferenceSystem& equations);
// Local row-major arrays include one extra layer on each side.
void buildSystemBlock(const RectangleMesh& mesh, int firstI, int firstJ, int nx, int ny,
                      double* diagonal, double* rightHandSide);

void applyOperator(const RectangleMesh& mesh, const DifferenceSystem& equations,
                   const GridFunction& input, GridFunction& result);

struct IterationResult {
    bool converged;
    long long iterations;
    long long restarts;
    double lastChange;
    double residualNorm;
};

double scalarProduct(const RectangleMesh& mesh,
                     const GridFunction& first, const GridFunction& second);

double functionNorm(const RectangleMesh& mesh, const GridFunction& values);

void applyPreconditioner(const RectangleMesh& mesh, const DifferenceSystem& equations,
                        const GridFunction& residual, GridFunction& preconditioned);

IterationResult solveConjugateGradient(const RectangleMesh& mesh,
                                      const DifferenceSystem& equations,
                                      GridFunction& solution, double tolerance,
                                      long long iterationLimit = 0);

int readIntervalCount(const string& text);
int readThreadCount(const string& text);
double readTolerance(const string& text);

void saveSolution(const RectangleMesh& mesh, const GridFunction& solution,
                  const string& filename);

#endif
