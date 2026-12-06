#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <chrono>
#include <string>
#include <omp.h>


using namespace std;


const double TOP_VALUE = 100.0;
const double OTHER_BOUNDARY = 0.0;
const double TOLERANCE = 1e-6;
const int MAX_ITERATIONS = 1000000;


size_t indexOf(int row, int col, size_t width)
{
    return static_cast<size_t>(row) * width + static_cast<size_t>(col);
}


void initialiseGrid(vector<double>& grid, int N)
{
    size_t width = static_cast<size_t>(N) + 2;
    fill(grid.begin(), grid.end(), OTHER_BOUNDARY);
    for (int col = 0; col < static_cast<int>(width); col++)
        grid[indexOf(0, col, width)] = TOP_VALUE;
}


static inline double updateRow(const double* cur, double* nxt, int row, int N, size_t width)
{
    double rowMax = 0.0;
    const double* up = cur + (size_t)(row - 1) * width;
    const double* mid = cur + (size_t)row * width;
    const double* down = cur + (size_t)(row + 1) * width;
    double* out = nxt + (size_t)row * width;
    for (int col = 1; col <= N; col++)
    {
        double v = 0.25 * (up[col] + down[col] + mid[col - 1] + mid[col + 1]);
        out[col] = v;
        double change = abs(v - mid[col]);
        if (change > rowMax) rowMax = change;
    }
    return rowMax;
}


// MODE 0: loop parallelism 
double performIteration(const vector<double>& current, vector<double>& next, int N, int threadCount)
{
    size_t width = static_cast<size_t>(N) + 2;
    double maxChange = 0.0;
    const double* cur = current.data();
    double* nxt = next.data();


#pragma omp parallel num_threads(threadCount)
    {
        double localMaxChange = 0.0;
#pragma omp for schedule(static)
        for (int row = 1; row <= N; row++)
        {
            double m = updateRow(cur, nxt, row, N, width);
            if (m > localMaxChange) localMaxChange = m;
        }
#pragma omp critical
        {
            if (localMaxChange > maxChange) maxChange = localMaxChange;
        }
    }
    return maxChange;
}


// MODE 1: SPMD (one parallel region for the whole solve)
const double* solveSpmd(vector<double>& a, vector<double>& b, int N, int threadCount,
    int& iterations, double& error)
{
    size_t width = static_cast<size_t>(N) + 2;
    const double* cur = a.data();
    double* nxt = b.data();
    vector<double> localMax(static_cast<size_t>(threadCount) * 8, 0.0);
    bool done = false;
    iterations = 0;
    error = 0.0;


#pragma omp parallel num_threads(threadCount)
    {
        int tid = omp_get_thread_num();
        while (!done)
        {
            double local = 0.0;
#pragma omp for schedule(static)
            for (int row = 1; row <= N; row++)
            {
                double m = updateRow(cur, nxt, row, N, width);
                if (m > local) local = m;
            }
            localMax[static_cast<size_t>(tid) * 8] = local;
#pragma omp barrier
#pragma omp single
            {
                double m = 0.0;
                for (int t = 0; t < threadCount; t++)
                    m = max(m, localMax[static_cast<size_t>(t) * 8]);
                error = m;
                const double* oldCur = cur;
                cur = nxt;
                nxt = const_cast<double*>(oldCur);
                iterations++;
                if (error <= TOLERANCE || iterations >= MAX_ITERATIONS)
                    done = true;
            }
        }
    }
    return cur;
}


double computeChecksum(const double* grid, int N)
{
    size_t width = static_cast<size_t>(N) + 2;
    double sum = 0.0;
    for (int row = 1; row <= N; row++)
        for (int col = 1; col <= N; col++)
            sum += grid[indexOf(row, col, width)];
    return sum;
}


static bool parseInt(const char* s, int& out)
{
    try { size_t p = 0; out = stoi(s, &p); return p == string(s).length(); }
    catch (...) { return false; }
}


int main(int argc, char* argv[])
{

    int N = 32;
    int threadCount = omp_get_max_threads();
    int mode = 0;
    string dumpFile;


    if (argc >= 2 && !parseInt(argv[1], N)) { cout << "Invalid grid size.\n";   return 1; }
    if (argc >= 3 && !parseInt(argv[2], threadCount)) { cout << "Invalid thread count.\n"; return 1; }
    if (argc >= 4 && !parseInt(argv[3], mode)) { cout << "Invalid mode.\n";         return 1; }
    if (argc >= 5) dumpFile = argv[4];


    if (N <= 0 || N > 10000) { cout << "Grid size must be between 1 and 10000.\n";  return 1; }
    if (threadCount <= 0 || threadCount > 256) { cout << "Thread count must be between 1 and 256.\n"; return 1; }
    if (mode != 0 && mode != 1) { cout << "Mode must be 0 (loop) or 1 (SPMD).\n";      return 1; }


    omp_set_dynamic(0);


    size_t width = static_cast<size_t>(N) + 2;
    size_t totalCells = width * width;
    vector<double> current(totalCells, 0.0);
    vector<double> next(totalCells, 0.0);
    initialiseGrid(current, N);
    initialiseGrid(next, N);


    int iterations = 0;
    double error = 0.0;
    const double* result = nullptr;


    auto start = chrono::steady_clock::now();
    if (mode == 0)
    {
        while (iterations < MAX_ITERATIONS)
        {
            error = performIteration(current, next, N, threadCount);
            current.swap(next);
            iterations++;
            if (error <= TOLERANCE) break;
        }
        result = current.data();
    }
    else
    {
        result = solveSpmd(current, next, N, threadCount, iterations, error);
    }
    auto end = chrono::steady_clock::now();
    double elapsed = chrono::duration<double>(end - start).count();


    cout << fixed << setprecision(8);
    cout << "\nOpenMP Jacobi - 2D Laplace Equation (" << (mode == 0 ? "loop parallelism" : "SPMD region") << ")\n";
    cout << "Grid size: " << N << " x " << N << "\n";
    cout << "Requested threads: " << threadCount << "\n";
    cout << "Iterations: " << iterations << "\n";
    cout << "Final maximum error: " << error << "\n";
    cout << "Checksum: " << computeChecksum(result, N) << "\n";
    cout << "Execution time: " << elapsed << " seconds\n";
    cout << (error <= TOLERANCE ? "Convergence: Achieved\n"
        : "Convergence: Maximum iterations reached\n");


    if (!dumpFile.empty())
    {
        ofstream out(dumpFile, ios::binary);
        out.write(reinterpret_cast<const char*>(result), totalCells * sizeof(double));
    }
    return 0;
}