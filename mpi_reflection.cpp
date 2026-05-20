#include <mpi.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>


inline double a_formula(int i, int j) {
    double s = std::sin(0.001 * (i + 2 * j + 1));
    double c = std::cos(0.001 * (2 * i - j + 1));
    double p = std::sin(0.0007 * (i * 37 + j * 101 + 13));

    double val = 0.7 * s + 0.5 * c + 0.3 * p;
    return val;
}

inline double x_formula(int i) {
    return std::sin(0.01 * (i + 1)) + 0.5 * std::cos(0.013 * (i + 1));
}

// Разбиение столбцов по процессам
// сколько столбцов у процесса
inline int cols_for_rank(int n, int size, int rank) {
    int base = n / size;
    int rem  = n % size;
    return base + (rank < rem ? 1 : 0);
}

// Для разбиения строк в нормах оставляем блочное
inline int first_col_for_rank(int n, int size, int rank) {
    int base = n / size;
    int rem  = n % size;
    return rank * base + (rank < rem ? rank : rem);
}

inline int owner_of_col(int n, int size, int global_col) {
    return global_col % size;
}

inline int global_col_for_local(int size, int rank, int local_col) {
    return rank + local_col * size;
}

//глоб в лок
inline int local_col_index(int n, int size, int rank, int global_col) {
    int owner = owner_of_col(n, size, global_col);
    if (owner != rank) return -1;
    return global_col / size;
}

// Хранилище локальных 
// A_local[lj * n + i] = A(i, global_col)

inline double* local_col_ptr(std::vector<double>& A_local, int n, int lj) {
    return A_local.data() + (size_t)lj * n;
}

inline const double* local_col_ptr(const std::vector<double>& A_local, int n, int lj) {
    return A_local.data() + (size_t)lj * n;
}

// Генерация локальных столбцов и правой части
// b храним целиком на каждом процессе

void generate_slae_columns(int n,int size,int rank,int local_cols,int col0,std::vector<double>& A_local,std::vector<double>& b,std::vector<double>& x_exact)
{
    x_exact.resize(n);
    for (int i = 0; i < n; ++i) {
        x_exact[i] = x_formula(i);
    }

    A_local.assign((size_t)local_cols * n, 0.0);

    std::vector<double> b_local(n, 0.0);

    for (int lj = 0; lj < local_cols; ++lj) {
        int gj = global_col_for_local(size, rank, lj);
        double* col = local_col_ptr(A_local, n, lj);

        for (int i = 0; i < n; ++i) {
            col[i] = a_formula(i, gj);
        }
    }

    // Делаем диагональное преобладание.
    // Каждая строка i требует суммы по всем j != i, так что считаем локальный вклад,
    // затем складываем через Allreduce.
    std::vector<double> row_abs_local(n, 0.0), row_abs_global(n, 0.0);

    for (int lj = 0; lj < local_cols; ++lj) {
        int gj = global_col_for_local(size, rank, lj);
        const double* col = local_col_ptr(A_local, n, lj);

        for (int i = 0; i < n; ++i) {
            if (i != gj) row_abs_local[i] += std::abs(col[i]);
        }
    }

    MPI_Allreduce(row_abs_local.data(), row_abs_global.data(), n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    for (int i = 0; i < n; ++i) {
        int owner = owner_of_col(n, size, i);
        if (owner == rank) {
            int li = local_col_index(n, size, rank, i);
            double* diag_col = local_col_ptr(A_local, n, li);
            diag_col[i] = row_abs_global[i] + 10.0;
        }
    }

    // b = A * x_exact
    for (int lj = 0; lj < local_cols; ++lj) {
        int gj = global_col_for_local(size, rank, lj);
        const double xj = x_exact[gj];
        const double* col = local_col_ptr(A_local, n, lj);

        for (int i = 0; i < n; ++i) {
            b_local[i] += col[i] * xj;
        }
    }

    b.assign(n, 0.0);
    MPI_Allreduce(b_local.data(), b.data(), n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}

double residual_norm_formula(const std::vector<double>& x,const std::vector<double>& b,int n,int rank,int size)
{
    int row0 = first_col_for_rank(n, size, rank); 
    int rows = cols_for_rank(n, size, rank);

    double local_sum = 0.0;

    for (int i = row0; i < row0 + rows; ++i) {
        double rowsum = 0.0;
        for (int j = 0; j < n; ++j) {
            double val = a_formula(i, j);
            if (i != j) rowsum += std::abs(val);
        }

        double ax = 0.0;
        for (int j = 0; j < n; ++j) {
            double aij = (i == j) ? (rowsum + 10.0) : a_formula(i, j);
            ax += aij * x[j];
        }

        double r = ax - b[i];
        local_sum += r * r;
    }

    double global_sum = 0.0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return std::sqrt(global_sum);
}

double error_norm(const std::vector<double>& x,const std::vector<double>& x_exact,int n,int rank,int size)
{
    int row0 = first_col_for_rank(n, size, rank);
    int rows = cols_for_rank(n, size, rank);

    double local_sum = 0.0;
    for (int i = row0; i < row0 + rows; ++i) {
        double d = x[i] - x_exact[i];
        local_sum += d * d;
    }

    double global_sum = 0.0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return std::sqrt(global_sum);
}

// Метод отражений для столбцового хранения

bool reflection_solve_columns(std::vector<double>& A_local,std::vector<double>& b,std::vector<double>& x,int n,int size,int rank,int local_cols,int col0,double& T1,double& T2)
{
    x.assign(n, 0.0);

    std::vector<double> v(n, 0.0);

    double t1_start = MPI_Wtime();

    for (int k = 0; k < n - 1; ++k) {
        int owner = owner_of_col(n, size, k);

        double alpha = 0.0; //diag
        double normx = 0.0;

        std::fill(v.begin(), v.end(), 0.0);

        if (rank == owner) {
            int lk = local_col_index(n, size, rank, k);
            double* colk = local_col_ptr(A_local, n, lk);

            double tail_sq = 0.0;
            for (int i = k; i < n; ++i) {
                tail_sq += colk[i] * colk[i];
            }

            normx = std::sqrt(tail_sq);
            if (normx > 0.0) {
                alpha = (colk[k] >= 0.0) ? -normx : normx;

                for (int i = k; i < n; ++i) {
                    v[i] = colk[i];
                }
                v[k] -= alpha; //v = x-ae

                double normv_sq = 0.0;
                for (int i = k; i < n; ++i) {
                    normv_sq += v[i] * v[i];
                }

                double normv = std::sqrt(normv_sq);
                if (normv > 0.0) {
                    for (int i = k; i < n; ++i) {
                        v[i] /= normv;
                    }
                } else {
                    alpha = 0.0;
                }
            }
        }

        MPI_Bcast(&alpha, 1, MPI_DOUBLE, owner, MPI_COMM_WORLD);
        MPI_Bcast(v.data() + k, n - k, MPI_DOUBLE, owner, MPI_COMM_WORLD);

        if (alpha == 0.0) continue;

        // Обновляем все локальные столбцы j >= k:
        // a_j := a_j - 2 v (v^T a_j)
        for (int lj = 0; lj < local_cols; ++lj) {
            int gj = global_col_for_local(size, rank, lj);
            if (gj < k) continue;

            double* col = local_col_ptr(A_local, n, lj);

            double dot = 0.0;
            for (int i = k; i < n; ++i) {
                dot += v[i] * col[i];
            }

            double beta = 2.0 * dot;
            for (int i = k; i < n; ++i) {
                col[i] -= beta * v[i];
            }
        }

        // Обновляем b
        double dotb = 0.0;
        for (int i = k; i < n; ++i) {
            dotb += v[i] * b[i];
        }
        dotb *= 2.0;

        for (int i = k; i < n; ++i) {
            b[i] -= dotb * v[i];
        }

        // Явно чистим k-й столбец у владельца
        if (rank == owner) {
            int lk = local_col_index(n, size, rank, k);
            double* colk = local_col_ptr(A_local, n, lk);

            colk[k] = alpha;
            for (int i = k + 1; i < n; ++i) {
                colk[i] = 0.0;
            }
        }
    }

    double t1_end = MPI_Wtime();
    T1 = t1_end - t1_start;

    double t2_start = MPI_Wtime();

    // Обратный ход: x[i] вычисляет владелец диагонального столбца i
    for (int i = n - 1; i >= 0; --i) {
        double s = 0.0;

        for (int j = i + 1; j < n; ++j) {
            int owner_j = owner_of_col(n, size, j);
            if (owner_j == rank) {
                int lj = local_col_index(n, size, rank, j);
                const double* colj = local_col_ptr(A_local, n, lj);
                s += colj[i] * x[j];
            }
        }

        double global_s = 0.0;
        MPI_Allreduce(&s, &global_s, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        double xi = 0.0;
        int owner = owner_of_col(n, size, i);
        if (rank == owner) {
            int li = local_col_index(n, size, rank, i);
            const double* diag_col = local_col_ptr(A_local, n, li);
            xi = (b[i] - global_s) / diag_col[i];
        }

    MPI_Bcast(&xi, 1, MPI_DOUBLE, owner, MPI_COMM_WORLD);
    x[i] = xi;
    }

    double t2_end = MPI_Wtime();
    T2 = t2_end - t2_start;

    return true;
}

// main

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 2) {
        if (rank == 0) {
            std::cerr << "Usage: mpirun -np <p> program <n>\n";
        }
        MPI_Finalize();
        return 1;
    }

    int n = std::atoi(argv[1]);
    if (n <= 0) {
        if (rank == 0) {
            std::cerr << "n must be positive\n";
        }
        MPI_Finalize();
        return 1;
    }

    int local_cols = cols_for_rank(n, size, rank);
    int col0 = 0;

    std::vector<double> A_local;
    std::vector<double> b;
    std::vector<double> b0;
    std::vector<double> x_exact;
    std::vector<double> x;

    generate_slae_columns(n, size, rank, local_cols, col0, A_local, b, x_exact);
    b0 = b;

    double T1 = 0.0, T2 = 0.0;
    reflection_solve_columns(A_local, b, x, n, size, rank, local_cols, col0, T1, T2);

    double Tall = T1 + T2;

    double T1_max = 0.0, T2_max = 0.0, Tall_max = 0.0;
    MPI_Reduce(&T1,   &T1_max,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&T2,   &T2_max,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&Tall, &Tall_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    double res = residual_norm_formula(x, b0, n, rank, size);
    double err = error_norm(x, x_exact, n, rank, size);

    if (rank == 0) {
        std::cout << std::fixed << std::setprecision(8);
        std::cout << n << " " << size << " "
                  << T1_max << " " << T2_max << " " << Tall_max << " "
                  << res * 1e6 << " " << err * 1e6 << "\n";
    }

    MPI_Finalize();
    return 0;
}