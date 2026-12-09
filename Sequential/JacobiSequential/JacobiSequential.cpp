
#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <chrono>
#include <string>
#include <cstddef>

using namespace std;

const double TOP_VALUE = 100.0;
const double OTHER_BOUNDARY = 0.0;
const double TOLERANCE = 1e-6;
const int MAX_ITERATIONS = 1000000;

size_t indexOf(int row, int col, int width)
{
    return static_cast<size_t>(row) * width + col;
}

void initialiseGrid(vector<double>& grid, int N)
{
    int width = N + 2;

    fill(grid.begin(), grid.end(), OTHER_BOUNDARY);

    for (int col = 0; col < width; col++)
    {
        grid[indexOf(0, col, width)] = TOP_VALUE;
    }

    for (int row = 0; row < width; row++)
    {
        grid[indexOf(row, 0, width)] = OTHER_BOUNDARY;
        grid[indexOf(row, width - 1, width)] = OTHER_BOUNDARY;
    }

    for (int col = 0; col < width; col++)
    {
        grid[indexOf(width - 1, col, width)] = OTHER_BOUNDARY;
    }
}

double performIteration(
    const vector<double>& current,
    vector<double>& next,
    int N)
{
    int width = N + 2;
    double maxChange = 0.0;

    for (int row = 1; row <= N; row++)
    {
        for (int col = 1; col <= N; col++)
        {
            size_t index = indexOf(row, col, width);

            double newValue = 0.25 * (
                current[indexOf(row - 1, col, width)] +
                current[indexOf(row + 1, col, width)] +
                current[indexOf(row, col - 1, width)] +
                current[indexOf(row, col + 1, width)]
                );

            next[index] = newValue;

            double change = abs(newValue - current[index]);

            if (change > maxChange)
            {
                maxChange = change;
            }
        }
    }

    return maxChange;
}

double calculateChecksum(const vector<double>& grid, int N)
{
    int width = N + 2;
    double checksum = 0.0;

    for (int row = 1; row <= N; row++)
    {
        for (int col = 1; col <= N; col++)
        {
            checksum += grid[indexOf(row, col, width)];
        }
    }

    return checksum;
}

int main(int argc, char* argv[])
{
    int N = 100;

    if (argc >= 2)
    {
        try
        {
            size_t position = 0;
            string argument = argv[1];

            N = stoi(argument, &position);

            if (position != argument.length())
            {
                cout << "Invalid grid size.\n";
                return 1;
            }
        }
        catch (...)
        {
            cout << "Invalid grid size.\n";
            return 1;
        }
    }

    if (N <= 0 || N > 4096)
    {
        cout << "Grid size must be between 1 and 4096.\n";
        return 1;
    }

    int width = N + 2;

    size_t totalCells = static_cast<size_t>(width) * width;

    vector<double> current(totalCells, OTHER_BOUNDARY);
    vector<double> next(totalCells, OTHER_BOUNDARY);

    initialiseGrid(current, N);
    initialiseGrid(next, N);

    int iterations = 0;
    double error = 0.0;

    auto start = chrono::steady_clock::now();

    while (iterations < MAX_ITERATIONS)
    {
        error = performIteration(current, next, N);

        current.swap(next);

        iterations++;

        if (error <= TOLERANCE)
        {
            break;
        }
    }

    auto end = chrono::steady_clock::now();

    double elapsed =
        chrono::duration<double>(end - start).count();

    double checksum = calculateChecksum(current, N);

    cout << fixed << setprecision(8);

    cout << "\nSequential Jacobi - 2D Laplace Equation\n";
    cout << "Grid size: " << N << " x " << N << "\n";
    cout << "Iterations: " << iterations << "\n";
    cout << "Final maximum error: " << error << "\n";
    cout << "Execution time: " << elapsed << " seconds\n";
    cout << "Interior grid checksum: " << checksum << "\n";

    if (error <= TOLERANCE)
    {
        cout << "Convergence: Achieved\n";
    }
    else
    {
        cout << "Convergence: Maximum iterations reached\n";
    }

    return 0;
}
