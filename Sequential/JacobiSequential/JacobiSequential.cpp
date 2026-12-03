
#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <chrono>
#include <string>

using namespace std;

const double TOP_VALUE = 100.0;
const double OTHER_BOUNDARY = 0.0;
const double TOLERANCE = 1e-6;
const int MAX_ITERATIONS = 1000000;

// Convert a 2D position into a 1D vector index.
int indexOf(int row, int col, int width)
{
    return row * width + col;
}

// Initialise the grid and its boundary values.
void initialiseGrid(vector<double>& grid, int N)
{
    int width = N + 2;

    fill(grid.begin(), grid.end(), OTHER_BOUNDARY);

    // Top boundary = 100.0.
    for (int col = 0; col < width; col++)
    {
        grid[indexOf(0, col, width)] = TOP_VALUE;
    }

    // Left, right and bottom boundaries = 0.0.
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

// Perform one Jacobi iteration.
// Every new value uses the previous iteration's grid.
double performIteration(
    const vector<double>& current,
    vector<double>& next,
    int N)
{
    double localMaxChange = 0.0;
    int width = N + 2;

    // Calculate every interior grid point.
    for (int row = 1; row <= N; row++)
    {
        for (int col = 1; col <= N; col++)
        {
            int index = indexOf(row, col, width);

            double newValue = 0.25 * (
                current[indexOf(row - 1, col, width)] +
                current[indexOf(row + 1, col, width)] +
                current[indexOf(row, col - 1, width)] +
                current[indexOf(row, col + 1, width)]
                );

            next[index] = newValue;

            // Calculate the absolute difference.
            double change = abs(newValue - current[index]);

            if (change > localMaxChange)
            {
                localMaxChange = change;
            }
        }
    }

    return localMaxChange;
}

int main(int argc, char* argv[])
{
    int N = 100;

    // Read grid size from command-line argument.
    if (argc >= 2)
    {
        try
        {
            size_t position = 0;
            N = stoi(argv[1], &position);

            if (position != string(argv[1]).length())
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

    if (N <= 0 || N > 10000)
    {
        cout << "Grid size must be between 1 and 10000.\n";
        return 1;
    }

    int width = N + 2;
    int totalCells = width * width;

    vector<double> current(totalCells, 0.0);
    vector<double> next(totalCells, 0.0);

    initialiseGrid(current, N);
    initialiseGrid(next, N);

    int iterations = 0;
    double error = 0.0;

    // Start measuring execution time.
    auto start = chrono::steady_clock::now();

    while (iterations < MAX_ITERATIONS)
    {
        error = performIteration(current, next, N);

        // Swap only after all interior cells are updated.
        current.swap(next);

        iterations++;

        // Stop when the maximum change reaches tolerance.
        if (error <= TOLERANCE)
        {
            break;
        }
    }

    auto end = chrono::steady_clock::now();

    double elapsed =
        chrono::duration<double>(end - start).count();

    cout << fixed << setprecision(8);

    cout << "\nSequential Jacobi - 2D Laplace Equation\n";
    cout << "Grid size: " << N << " x " << N << "\n";
    cout << "Iterations: " << iterations << "\n";
    cout << "Final maximum error: " << error << "\n";
    cout << "Execution time: " << elapsed << " seconds\n";

    if (error <= TOLERANCE)
        cout << "Convergence: Achieved\n";
    else
        cout << "Convergence: Maximum iterations reached\n";

    return 0;
}
