#pragma once

#include <cstdint>
#include <string>

namespace neuralpy::cpu {

enum class GemmTranspose { NoTrans, Trans };

// Optional runtime-discovered CBLAS integration.  When no BLAS library is
// available the caller uses the built-in OpenMP fallback GEMM instead.
// Both float32 (sgemm) and float64 (dgemm) are detected independently so a
// library exposing only one precision still accelerates that precision.
void configure_blas(const std::string& library_path);
bool blas_available();
std::string blas_info();
std::string blas_symbol();

// Coordinate BLAS worker threads with NeuralPy's OpenMP kernels when the
// discovered library exposes an OpenBLAS-compatible thread-control symbol.
// Returns true when the thread count was applied.
bool set_blas_threads(int threads);
// Return the BLAS library's active thread count, or -1 if unavailable.
int blas_threads();

// C = alpha * op(A) * op(B) + beta * C, row-major storage.
// A is MxK (NoTrans) or KxM (Trans), B is KxN (NoTrans) or NxK (Trans).
bool blas_gemm(
    int m, int n, int k,
    GemmTranspose trans_a, GemmTranspose trans_b,
    double alpha, const double* a, int lda,
    const double* b, int ldb,
    double beta, double* c, int ldc);

bool blas_gemm(
    int m, int n, int k,
    GemmTranspose trans_a, GemmTranspose trans_b,
    float alpha, const float* a, int lda,
    const float* b, int ldb,
    float beta, float* c, int ldc);

// Built-in row-oriented OpenMP fallback (used when no CBLAS is found);
// same layout contract as blas_gemm.
void fallback_gemm(
    int m, int n, int k,
    GemmTranspose trans_a, GemmTranspose trans_b,
    double alpha, const double* a, int lda,
    const double* b, int ldb,
    double beta, double* c, int ldc);

void fallback_gemm(
    int m, int n, int k,
    GemmTranspose trans_a, GemmTranspose trans_b,
    float alpha, const float* a, int lda,
    const float* b, int ldb,
    float beta, float* c, int ldc);

void gemm(
    int m, int n, int k,
    GemmTranspose trans_a, GemmTranspose trans_b,
    double alpha, const double* a, int lda,
    const double* b, int ldb,
    double beta, double* c, int ldc);

void gemm(
    int m, int n, int k,
    GemmTranspose trans_a, GemmTranspose trans_b,
    float alpha, const float* a, int lda,
    const float* b, int ldb,
    float beta, float* c, int ldc);

}  // namespace neuralpy::cpu
