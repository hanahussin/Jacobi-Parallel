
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

// Convert a 2D row/column position into a 1D vector index.
size_t indexOf(int row, int col, int width)
{
    return static_cast<size_t>(row) * width + col;
}

// Initialise the grid and apply the boundary conditions.
void initialiseGrid(vector<double>& grid, int N)
{
    int width = N + 2;

    fill(grid.begin(), grid.end(), OTHER_BOUNDARY);

    // Top boundary = 100.
    for (int col = 0; col < width; col++)
    {
        grid[indexOf(0, col, width)] = TOP_VALUE;
    }

    // Left, right and bottom boundaries = 0.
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
    int width = N + 2;
    double maxChange = 0.0;

    // Calculate all interior grid points.
    for (int row = 1; row <= N; row++)
    {
        for (int col = 1; col <= N; col++)
        {
            size_t index = indexOf(row, col, width);

            // Average the four neighbouring values.
            double newValue = 0.25 * (
                current[indexOf(row - 1, col, width)] +
                current[indexOf(row + 1, col, width)] +
                current[indexOf(row, col - 1, width)] +
                current[indexOf(row, col + 1, width)]
                );

            next[index] = newValue;

            // Calculate the absolute change.
            double change = abs(newValue - current[index]);

            if (change > maxChange)
            {
                maxChange = change;
            }
        }
    }

    return maxChange;
}

// Calculate the sum of all interior grid values.
// This checksum can be compared with the MPI result.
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

    // Read the grid size from the command-line argument.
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

    // Validate the grid size.
    if (N <= 0 || N > 4096)
    {
        cout << "Grid size must be between 1 and 4096.\n";
        return 1;
    }

    int width = N + 2;

    // Allocate the current and next grids.
    size_t totalCells = static_cast<size_t>(width) * width;

    vector<double> current(totalCells, OTHER_BOUNDARY);
    vector<double> next(totalCells, OTHER_BOUNDARY);

    // Initialise both grids with identical boundary conditions.
    initialiseGrid(current, N);
    initialiseGrid(next, N);

    int iterations = 0;
    double error = 0.0;

    // Start measuring execution time.
    auto start = chrono::steady_clock::now();

    // Perform Jacobi iterations until convergence
    // or the maximum iteration limit is reached.
    while (iterations < MAX_ITERATIONS)
    {
        error = performIteration(current, next, N);

        // Swap only after all interior cells are updated.
        current.swap(next);

        iterations++;

        // Stop when the maximum change reaches the tolerance.
        if (error <= TOLERANCE)
        {
            break;
        }
    }

    // Stop measuring execution time.
    auto end = chrono::steady_clock::now();

    double elapsed =
        chrono::duration<double>(end - start).count();

    // Calculate the final interior checksum.
    double checksum = calculateChecksum(current, N);

    // Display the results.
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
