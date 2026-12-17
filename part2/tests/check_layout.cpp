#define main part2_solver_main
#include "../part2_mpi.cpp"
#undef main
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace part2;

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static void checkAxis(int intervals, int parts) {
    std::vector<int> owners(intervals + 1, 0);
    int previousEnd = 0, minLength = intervals, maxLength = 0;
    for (int c = 0; c < parts; ++c) {
        const AxisRange b = splitAxis(intervals, parts, c);
        require(b.begin == previousEnd && b.end <= intervals && b.ownedCount() > 0,
                "Invalid or empty subdomain");
        previousEnd = b.end;
        minLength = std::min(minLength, b.end - b.begin);
        maxLength = std::max(maxLength, b.end - b.begin);
        for (int i = b.firstOwnedNode(); i < b.end; ++i) ++owners.at(i);
    }
    require(previousEnd == intervals && maxLength - minLength <= 1, "Unbalanced block lengths");
    for (int i = 0; i <= intervals; ++i)
        require(owners[i] == (i > 0 && i < intervals), "Gap or duplicate in node ownership");
}

static void checkGrid(int M, int N, int p) {
    const BlockLayout grid = selectBlockLayout(M, N, p);
    require(grid.x * grid.y == p, "Wrong process count");
    checkAxis(M, grid.x);
    checkAxis(N, grid.y);
    long long owned = 0;
    for (int x = 0; x < grid.x; ++x) {
        const AxisRange bx = splitAxis(M, grid.x, x);
        for (int y = 0; y < grid.y; ++y) {
            const AxisRange by = splitAxis(N, grid.y, y);
            const int nx = bx.end - bx.begin + 1, ny = by.end - by.begin + 1;
            require(nx <= 2 * ny && ny <= 2 * nx, "Block aspect ratio out of range");
            owned += 1LL * bx.ownedCount() * by.ownedCount();
        }
    }
    require(owned == (M - 1LL) * (N - 1LL), "Wrong total number of unknowns");
}

// Enumerate rectangular candidates independently of selectBlockLayout's divisor search.
static bool hasPartition(int M, int N, int p) {
    for (int px = 1; px < M; ++px) {
        for (int py = 1; py < N; ++py) {
            if (px * py != p) continue;
            bool fits = true;
            for (int i = 0; i < px; ++i) {
                const int nx = 1 + (i+1)*M/px - i*M/px;
                for (int j = 0; j < py; ++j) {
                    const int ny = 1 + (j+1)*N/py - j*N/py;
                    if (nx > 2*ny || ny > 2*nx) fits = false;
                }
            }
            if (fits) return true;
        }
    }
    return false;
}

int main() {
    try {
        int cases = 0;
        for (int M = 2; M <= 19; ++M) {
            for (int N = 2; N <= 19; ++N) {
                for (int p = 1; p <= 20; ++p) {
                    bool found = true;
                    try { checkGrid(M, N, p); }
                    catch (const std::invalid_argument&) { found = false; }
                    require(found == hasPartition(M, N, p), "Wrong partition feasibility");
                    ++cases;
                }
            }
        }
        for (int p : {1, 2, 4}) checkGrid(80, 80, p);
        for (int p : {2, 4, 8, 16}) checkGrid(400, 600, p);
        for (int p : {4, 8, 16, 32}) checkGrid(800, 1200, p);
        std::cout << "PASS: " << cases << " small grids/process counts and all 11 required layouts\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
