#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#include <omp.h>

// ------------------------------
// Формулы генерации
// ------------------------------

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

// ------------------------------
// Генерация системы
// ------------------------------

void generate_slae(int n, double* A, double* b, double* x_exact) {

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
        x_exact[i] = x_formula(i);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { //по  строкам
        double rowsum = 0.0;
        double* Ai = A + (size_t)i * n;
        for (int j = 0; j < n; j++) {
            double val = a_formula(i, j);
            Ai[j] = val;
            if (i != j)
                rowsum += std::abs(val);
        }
        // Сильное диагональное преобладание
        Ai[i] = rowsum + 10.0;
    }

    // b = A * x_exact
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {

        const double* Ai = A + (size_t)i * n;
        double s = 0.0;

        #pragma omp simd reduction(+:s)
        for (int j = 0; j < n; j++)
            s += Ai[j] * x_exact[j];

        b[i] = s;
    }
}

double residual_norm(const double* A, const double* x, const double* b, int n) {

    double s = 0.0;
    #pragma omp parallel for reduction(+:s)
    for (int i = 0; i < n; i++) {
        const double* Ai = A + (size_t)i * n;
        double ax =0.0;
        #pragma omp simd reduction(+:ax)
        for (int j = 0; j < n; j++)
            ax += Ai[j] * x[j];
        double r = ax - b[i];
        s += r * r;
    }
    return std::sqrt(s);
}

double error_norm(const double* x,
                         const double* x_exact,
                         int n) {

    double s = 0.0;

    #pragma omp parallel for reduction(+:s)
    for (int i = 0; i < n; i++) {
        double d = x[i] - x_exact[i];
        s += d * d;
    }

    return std::sqrt(s);
}

// ------------------------------
// Ход 
// ------------------------------
bool reflection_solve(double* A, double* b, double* x, int n, double &T1, double &T2)
{
    double t1_start = omp_get_wtime();

    std::vector<double> v(n); //вектор отражения

    for (int k = 0; k < n - 1; ++k) {
    int m = n - k;

    // x = текущий столбец
    double tail = 0.0;
    for (int i = 1; i < m; ++i) {
        double val = A[(size_t)(k + i) * n + k];
        v[i] = val;
        tail += val * val;
    }

    v[0] = A[(size_t)k * n + k];
    
    double normx = std::sqrt(v[0] * v[0] + tail);

    double alpha = (v[0] >= 0.0) ? -normx : normx;
    v[0] -= alpha;

    double normv = std::sqrt(v[0] * v[0] + tail);

    for (int i = 0; i < m; ++i)
    v[i] /= normv;
        
    //(I - 2vv^T)a = a-2V(V^Ta)
    
    #pragma omp parallel for schedule(static)
    for (int j = k; j < n; ++j) {
        double dot = 0.0;
        for (int i = 0; i < m; ++i)
            dot += v[i] * A[(size_t)(k + i) * n + j];

        for (int i = 0; i < m; ++i)
            A[(size_t)(k + i) * n + j] -= 2.0 * v[i] * dot;
    }
    
    
    double dotb = 0.0;
    for (int i = 0; i < m; ++i)
        dotb += v[i] * b[k + i];

    for (int i = 0; i < m; ++i)
        b[k + i] -= 2.0 * v[i] * dotb;

    //подчистка нулей ниже диаг
    A[(size_t)k * n + k] = alpha;
    for (int i = k + 1; i < n; ++i)
        A[(size_t)i * n + k] = 0.0;
}

    double t1_end = omp_get_wtime();
    T1 = t1_end - t1_start;

    double t2_start = omp_get_wtime();

    for (int i = n-1; i >= 0; i--) {

        double s = 0.0;

        #pragma omp parallel for reduction(+:s)
        for (int j = i+1; j < n; j++)
            s += A[(size_t)i*n+j] * x[j];

        x[i] = (b[i] - s) / A[(size_t)i*n+i];
    }

    double t2_end = omp_get_wtime();
    T2 = t2_end - t2_start;

    return true;
}

// ------------------------------
// main
// ------------------------------

int main(int argc, char** argv) {

    if (argc < 3) {
        std::cerr << "Usage: program <n> <threads>\n";
        return 1;
    }

    int n = std::atoi(argv[1]);
    int threads = std::atoi(argv[2]);

    omp_set_num_threads(threads);

    std::vector<double> A((size_t)n*n);
    std::vector<double> b(n);
    std::vector<double> x_exact(n);
    std::vector<double> x(n,0.0);

    std::vector<double> A0((size_t)n*n);
    std::vector<double> b0(n);

    generate_slae(n, A.data(), b.data(), x_exact.data());

    memcpy(A0.data(), A.data(), (size_t)n*n*sizeof(double));

    memcpy(b0.data(), b.data(), n*sizeof(double));

    double T1, T2;

    reflection_solve(A.data(), b.data(), x.data(), n, T1, T2);
    double Tall = T1 + T2;

    double res = residual_norm(A0.data(), x.data(), b0.data(), n);
    double err = error_norm(x.data(), x_exact.data(), n);

    std::cout<<"n="<<n
             <<" threads="<<threads<<"\n";

    std::cout<<"T1="<<T1<<"\n";
    std::cout<<"T2="<<T2<<"\n";
    std::cout<<"Tall="<<Tall<<"\n";

    std::cout<<"||Ax-b||="<<res<<"\n";
    std::cout<<"||x-x_exact||="<<err<<"\n";

    return 0;
}