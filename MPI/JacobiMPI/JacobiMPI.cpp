#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <chrono>
#include <string>
#include <cstddef>
#include <mpi.h>

using namespace std;

// Same settings as Sequential Jacobi.
const double TOP_VALUE = 100.0;
const double OTHER_BOUNDARY = 0.0;
const double TOLERANCE = 1e-6;
const int MAX_ITERATIONS = 1000000;

// Convert a 2D row/column position into a 1D vector index.
size_t indexOf(int row, int col, int width)
{
    return static_cast<size_t>(row) * width + col;
}

// Perform one Jacobi iteration on the rows owned by this process.
double performIteration(
    const vector<double>& current,
    vector<double>& next,
    int localRows,
    int N)
{
    int width = N + 2;
    double localMaxChange = 0.0;

    // Only calculate the interior rows owned by this process.
    for (int row = 1; row <= localRows; row++)
    {
        for (int col = 1; col <= N; col++)
        {
            size_t index = indexOf(row, col, width);

            // Average the four neighbouring values.
            // All values come from the previous iteration.
            double newValue = 0.25 * (
                current[indexOf(row - 1, col, width)] +
                current[indexOf(row + 1, col, width)] +
                current[indexOf(row, col - 1, width)] +
                current[indexOf(row, col + 1, width)]
                );

            next[index] = newValue;

            // Calculate the absolute change.
            double change = abs(newValue - current[index]);

            if (change > localMaxChange)
            {
                localMaxChange = change;
            }
        }
    }

    return localMaxChange;
}

// Exchange neighbouring rows between MPI processes.
void exchangeHaloRows(
    vector<double>& current,
    int localRows,
    int width,
    int rank,
    int size)
{
    int up = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    int down = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;

    // Send the last owned row down.
    // Receive the upper neighbour's last row into the top halo.
    MPI_Sendrecv(
        &current[indexOf(localRows, 0, width)],
        width,
        MPI_DOUBLE,
        down,
        10,

        &current[indexOf(0, 0, width)],
        width,
        MPI_DOUBLE,
        up,
        10,

        MPI_COMM_WORLD,
        MPI_STATUS_IGNORE
    );

    // Send the first owned row up.
    // Receive the lower neighbour's first row into the bottom halo.
    MPI_Sendrecv(
        &current[indexOf(1, 0, width)],
        width,
        MPI_DOUBLE,
        up,
        20,

        &current[indexOf(localRows + 1, 0, width)],
        width,
        MPI_DOUBLE,
        down,
        20,

        MPI_COMM_WORLD,
        MPI_STATUS_IGNORE
    );
}

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    //  Read the grid size.


    int N = 100;
    int validInput = 1;

    if (rank == 0 && argc >= 2)
    {
        try
        {
            size_t position = 0;
            string argument = argv[1];

            N = stoi(argument, &position);

            if (position != argument.length())
            {
                validInput = 0;
            }
        }
        catch (...)
        {
            validInput = 0;
        }
    }

    MPI_Bcast(&validInput, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (!validInput || N <= 0 || N > 4096)
    {
        if (rank == 0)
        {
            cout << "Invalid grid size. Use a value between 1 and 4096.\n";
        }

        MPI_Finalize();
        return 1;
    }

    if (size > N)
    {
        if (rank == 0)
        {
            cout << "Number of processes cannot exceed the grid size.\n";
        }

        MPI_Finalize();
        return 1;
    }

    int width = N + 2;

    // Divide rows among processes.


    int baseRows = N / size;
    int remainder = N % size;

    // Processes with lower ranks receive one extra row
    // when the division is uneven.
    int localRows = baseRows + (rank < remainder ? 1 : 0);

    // First global interior row owned by this process.
    int globalStartRow =
        rank * baseRows + min(rank, remainder) + 1;

    // Each process stores:
    // localRows owned rows + 2 halo rows.
    vector<double> current(
        static_cast<size_t>(localRows + 2) * width,
        OTHER_BOUNDARY
    );

    vector<double> next(
        static_cast<size_t>(localRows + 2) * width,
        OTHER_BOUNDARY
    );

    // Initialise physical boundary conditions.


    // Only process 0 has the physical top boundary.
    if (rank == 0)
    {
        for (int col = 0; col < width; col++)
        {
            current[indexOf(0, col, width)] = TOP_VALUE;
            next[indexOf(0, col, width)] = TOP_VALUE;
        }
    }

    // The physical bottom boundary is zero.
    // All other boundary values are also zero.
    // The vectors were initially filled with zero.

    // Display row distribution.


    if (rank == 0)
    {
        cout << "\nMPI Jacobi - 2D Laplace Equation\n";
        cout << "Grid size: " << N << " x " << N << "\n";
        cout << "Number of processes: " << size << "\n";
        cout << "Row distribution:\n";

        for (int process = 0; process < size; process++)
        {
            int rows = baseRows + (process < remainder ? 1 : 0);

            int startRow =
                process * baseRows + min(process, remainder) + 1;

            cout << "Process " << process
                << ": " << rows << " rows"
                << " (global rows " << startRow
                << " to " << startRow + rows - 1 << ")\n";
        }
    }

    // Start parallel execution timing.


    int iterations = 0;
    double globalError = 0.0;

    MPI_Barrier(MPI_COMM_WORLD);

    double startTime = MPI_Wtime();

    // Perform Jacobi iterations.


    while (iterations < MAX_ITERATIONS)
    {
        // Exchange neighbouring rows before calculating.
        exchangeHaloRows(
            current,
            localRows,
            width,
            rank,
            size
        );

        // Calculate this process's assigned rows.
        double localError = performIteration(
            current,
            next,
            localRows,
            N
        );

        // Find the maximum error across ALL processes.
        MPI_Allreduce(
            &localError,
            &globalError,
            1,
            MPI_DOUBLE,
            MPI_MAX,
            MPI_COMM_WORLD
        );

        // Swap arrays after all local calculations finish.
        current.swap(next);

        iterations++;

        // All processes use the same global convergence value.
        if (globalError <= TOLERANCE)
        {
            break;
        }
    }

        // Stop timing.
 

    double localElapsed = MPI_Wtime() - startTime;
    double executionTime = 0.0;

         // Use the slowest process's elapsed time.
    MPI_Reduce(
        &localElapsed,
        &executionTime,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

     // Gather the final grid on process 0.


    vector<double> globalGrid;
    vector<int> receiveCounts;
    vector<int> displacements;

    if (rank == 0)
    {
        globalGrid.assign(
            static_cast<size_t>(N + 2) * width,
            OTHER_BOUNDARY
        );

        receiveCounts.resize(size);
        displacements.resize(size);

        // Restore the physical top boundary.
        for (int col = 0; col < width; col++)
        {
            globalGrid[indexOf(0, col, width)] = TOP_VALUE;
        }

        // Calculate the receive positions for every process.
        for (int process = 0; process < size; process++)
        {
            int rows =
                baseRows + (process < remainder ? 1 : 0);

            int startRow =
                process * baseRows + min(process, remainder) + 1;

            receiveCounts[process] = rows * width;
            displacements[process] = startRow * width;
        }
    }

    // Send only owned rows, excluding halo rows.
    MPI_Gatherv(
        &current[indexOf(1, 0, width)],
        localRows * width,
        MPI_DOUBLE,

        (rank == 0) ? globalGrid.data() : nullptr,
        (rank == 0) ? receiveCounts.data() : nullptr,
        (rank == 0) ? displacements.data() : nullptr,
        MPI_DOUBLE,

        0,
        MPI_COMM_WORLD
    );

    // Calculate final interior grid checksum.


    if (rank == 0)
    {
        double checksum = 0.0;

        for (int row = 1; row <= N; row++)
        {
            for (int col = 1; col <= N; col++)
            {
                checksum += globalGrid[indexOf(row, col, width)];
            }
        }
        // Display final results.

        cout << fixed << setprecision(8);

        cout << "\nIterations: " << iterations << "\n";
        cout << "Final maximum error: " << globalError << "\n";
        cout << "Execution time: " << executionTime << " seconds\n";
        cout << "Interior grid checksum: " << checksum << "\n";

        if (globalError <= TOLERANCE)
        {
            cout << "Convergence: Achieved\n";
        }
        else
        {
            cout << "Convergence: Maximum iterations reached\n";
        }
    }

    MPI_Finalize();

    return 0;
}
