#include "fmm.hpp"

int main() {
    std::cout << "Fast Matrix Multiplication" << std::endl;

    create_rand_matrix("a", std::pow(2, 10) + 16);
    create_rand_matrix("b", std::pow(2, 10) + 16);

    size_t a;
    size_t b;

#ifdef USE_TYPE_INT
    int* A = (int*)read_matrix("a", a);
    int* B = (int*)read_matrix("b", b);

    if (a != b) {
        throw std::runtime_error("fastmatrixmul: main: Matrices A and B must be of the same size.");
    }

    int* C = (int*)aligned_alloc(cache_size, a * a * sizeof(int));
    C = (int*)std::memset(C, 0, a * a * sizeof(int));

    int* D = (int*)aligned_alloc(cache_size, a * a * sizeof(int));
    D = (int*)std::memset(D, 0, a * a * sizeof(int));

    std::function<void(int*, int*, int*, const size_t)> f = naive_square_matmul;
    std::function<void(int*, int*, int*, const size_t)> g = block_square_matmul;
#else
    float* A = (float*)read_matrix("a", a);
    float* B = (float*)read_matrix("b", b);

    if (a != b) {
        throw std::runtime_error("fastmatrixmul: main: Matrices A and B must be of the same size.");
    }

    float* C = (float*)aligned_alloc(cache_size, a * a * sizeof(float));
    C = (float*)std::memset(C, 0, a * a * sizeof(float));

    float* D = (float*)aligned_alloc(cache_size, a * a * sizeof(float));
    D = (float*)std::memset(D, 0, a * a * sizeof(float));

    std::function<void(float*, float*, float*, const size_t)> f = naive_square_matmul;
    std::function<void(float*, float*, float*, const size_t)> g = block_square_matmul;
#endif

    time_matmul(f, A, B, C, a);
    time_matmul(g, A, B, D, a);
    
    auto ans = mat_equal(C, D, 4);
    std::cout << "Matrices equal: " << (ans ? "true" : "false") << "\n";

    if (ans == true) {
        return 0;
    } else {
        return 1;
    }
}
