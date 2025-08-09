#include <iostream>
#include <fstream>

#include <cstdlib>
#include <cstring>

#include <functional>
#include <chrono>

#include <new>
#include <array>
#include <random>

#ifdef __cpp_lib_hardware_interference_size
    constexpr size_t cache_size = std::hardware_destructive_interference_size; 
#else
    constexpr size_t cache_size = 64; // Cache size on my computer
#endif

// We'll use macros throughout instead of templates just because there's only two types, float and int, that I care about for this test. 
// I don't endorse this style in general.
#ifdef USE_TYPE_INT
    constexpr size_t block_size = cache_size / sizeof(int);
#else
    constexpr size_t block_size = cache_size / sizeof(float);
#endif

// Input: c needs to be a zero initialized square matrix of size n
#ifdef USE_TYPE_INT
void naive_square_matmul(int* A, int* B, int* C, const size_t n) {
#else
void naive_square_matmul(float* A, float* B, float* C, const size_t n) {
#endif
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            for (int k = 0; k < n; ++k) {
                C[row * n + col] += A[row * n + k] * B[k * n + col];
            }
        }
    }
}

// Input: c needs to be a zero initialized square matrix of size n
#ifdef USE_TYPE_INT
void block_square_matmul(int* A, int* B, int* C, const size_t n) 
#else
void block_square_matmul(float* A, float* B, float* C, const size_t n) 
#endif
{
    for (size_t block_col = 0; block_col < n; block_col += block_size) {
        for (size_t row = 0; row < n; ++row) {
            for (size_t block = 0; block < n; block += block_size) {
                for (size_t block_i = 0; block_i < block_size; ++block_i) {
                    for (size_t i = 0; i < block_size; i++) {
                        C[row * n + (block_col) + i] += A[row * n + (block + block_i)] * B[(block+ block_i) * n + (block_col + i)];
                    }
                }
            }
        }
    }

}

// This will write the random matrix to a file, so that we can check correctness using other software (like GNU Octave)
// The format looks like this:
//
// 4
// 1 2 3 4
// 2 3 4 1
// 3 4 1 2
// 4 1 2 3
//
// where the first line is the size of the square matrix, and all numbers are separated by spaces
// Same format for floating point
//
// If you want to mess with the possible values in the matrix, just change the lower and upper bound arguments in std::uniform_int_distribution or std::uniform_real_distribution
void create_rand_matrix(const std::string& filename, 
                        const size_t n = 1024) 
{
    std::ofstream file(filename); 

    if (!file) {
        throw std::runtime_error("fastmatrixmul: create_rand_matrix: Failed to open file for writing.");
    }

    std::random_device rd;
    std::mt19937 rng(rd());

#ifdef USE_TYPE_INT
    std::uniform_int_distribution<int> dist(0, 9);
#else
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
#endif

    file << n << "\n"; // Write the size of the matrix

    // Probably a faster way to do this, but so be it...
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            file << dist(rng) << " ";
        }
        file << "\n"; 
    }
}

// Input: n is not checked, only set, the file contains the size of the matrix
// Caller should check output of n after to see size of the matrix
void* read_matrix(const std::string& filename, size_t& n)
{
    std::ifstream file(filename); 

    if (!file) {
        throw std::runtime_error("fastmatrixmul: read_matrix: Failed to open file for reading.");
    }

    file.seekg(0, std::ios::beg); 
    file >> n; 

#ifdef USE_TYPE_INT
    int * mat = (int*)aligned_alloc(cache_size, n * n * sizeof(int));
#else
    float* mat = (float*)aligned_alloc(cache_size, n * n * sizeof(float));
#endif

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            file >> mat[i * n + j]; 
        }
    }

    return mat;
}

// Just a cute little routine to sanity check everything
#ifdef USE_TYPE_INT
void print_matrix(const int* mat, const size_t n, const std::string& name = "example")
#else
void print_matrix(const float* mat, const size_t n, const std::string& name = "example")
#endif
{
    std::cout << "===== MATRIX: " << name << " =========\n";
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            std::cout << mat[i * n + j] << " ";
        }
        std::cout << "\n";
    }    
    std::cout << "===== END MATRIX: " << name << " =====\n";
}

#ifdef USE_TYPE_INT
void time_matmul(std::function<void(int*, int*, int*, const size_t)> func, int* A, int* B, int* C, const size_t n)
#else
void time_matmul(std::function<void(float*, float*, float*, const size_t)> func, float* A, float* B, float* C, const size_t n)
#endif
{
    auto start_time = std::chrono::high_resolution_clock::now();

    func(A, B, C, n); 

    auto end_time = std::chrono::high_resolution_clock::now();

    // We can change this to nanoseconds if we want really high precision
    auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();

    //print_matrix(C, n, "C");
    std::cout << "Elapsed time: " << elapsed_time << " ms\n";
}

#ifdef USE_TYPE_INT
bool mat_equal(int* A, int* B, const size_t n)
#else
bool mat_equal(float* A, float* B, const size_t n)
#endif
{
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
#ifdef USE_TYPE_INT
            if (A[i * n + j] != B[i * n + j]) {
#else
            // Tolerance may need to be adjusted, depends...
            if (std::fabs(A[i * n + j] - B[i * n + j]) > 1e-12) {
#endif
                return false;
            }
        }
    }
    return true;
}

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


    return 0;
}
