#include "neuralpy/cpu/blas.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace neuralpy::cpu {
namespace {

constexpr int CBLAS_ROW_MAJOR = 101;
constexpr int CBLAS_NO_TRANS = 111;
constexpr int CBLAS_TRANS = 112;

using sgemm32_fn = void (*)(int, int, int, int, int, int, float,
                            const float*, int, const float*, int,
                            float, float*, int);
using sgemm64_fn = void (*)(int, int, int, int64_t, int64_t, int64_t, float,
                            const float*, int64_t, const float*, int64_t,
                            float, float*, int64_t);
using dgemm32_fn = void (*)(int, int, int, int, int, int, double,
                            const double*, int, const double*, int,
                            double, double*, int);
using dgemm64_fn = void (*)(int, int, int, int64_t, int64_t, int64_t, double,
                            const double*, int64_t, const double*, int64_t,
                            double, double*, int64_t);
using set_threads_fn = void (*)(int);
using get_threads_fn = int (*)();

struct BlasState {
    void* handle = nullptr;
    bool owns_handle = false;
    sgemm32_fn sgemm32 = nullptr;
    sgemm64_fn sgemm64 = nullptr;
    dgemm32_fn dgemm32 = nullptr;
    dgemm64_fn dgemm64 = nullptr;
    set_threads_fn set_threads = nullptr;
    get_threads_fn get_threads = nullptr;
    std::string library;
    std::string symbol = "none";
    std::string sgemm_symbol = "none";
    std::string dgemm_symbol = "none";
};

std::mutex g_blas_mutex;
BlasState g_blas;

void close_locked() {
    if (g_blas.owns_handle && g_blas.handle != nullptr) {
        dlclose(g_blas.handle);
    }
    g_blas = BlasState{};
}

void resolve_thread_controls_locked(void* handle) {
    // OpenBLAS symbol names vary between 32/64-bit-index builds and between
    // SciPy's bundled wheel and system installations.  Resolve a best-effort
    // setter/getter pair; absence is harmless.
    if (g_blas.set_threads == nullptr) {
        const char* setter_names[] = {
            "scipy_openblas_set_num_threads64_",
            "scipy_openblas_set_num_threads_64_",
            "openblas_set_num_threads64_",
            "openblas_set_num_threads",
            "goto_set_num_threads",
        };
        for (const char* name : setter_names) {
            if (auto fn = reinterpret_cast<set_threads_fn>(dlsym(handle, name))) {
                g_blas.set_threads = fn;
                break;
            }
        }
    }
    if (g_blas.get_threads == nullptr) {
        const char* getter_names[] = {
            "scipy_openblas_get_num_threads64_",
            "scipy_openblas_get_num_threads_64_",
            "openblas_get_num_threads64_",
            "openblas_get_num_threads",
        };
        for (const char* name : getter_names) {
            if (auto fn = reinterpret_cast<get_threads_fn>(dlsym(handle, name))) {
                g_blas.get_threads = fn;
                break;
            }
        }
    }
}

bool has_any_gemm_locked() {
    return g_blas.dgemm32 != nullptr || g_blas.dgemm64 != nullptr ||
           g_blas.sgemm32 != nullptr || g_blas.sgemm64 != nullptr;
}

bool try_symbols_locked(void* handle, bool owns, const std::string& name) {
    if (handle == nullptr) {
        return false;
    }
    sgemm64_fn s64 = nullptr;
    sgemm32_fn s32 = nullptr;
    dgemm64_fn d64 = nullptr;
    dgemm32_fn d32 = nullptr;
    std::string ssym = "none";
    std::string dsym = "none";

    // Prefer 64-bit-integer CBLAS symbols (NumPy/SciPy OpenBLAS64 wheels),
    // then fall back to the standard CBLAS ABI.  Both precisions may be
    // present in the same library.
    if (auto fn = reinterpret_cast<dgemm64_fn>(dlsym(handle, "scipy_cblas_dgemm64_"))) {
        d64 = fn;
        dsym = "scipy_cblas_dgemm64_";
    } else if (auto fn = reinterpret_cast<dgemm64_fn>(dlsym(handle, "cblas_dgemm64_"))) {
        d64 = fn;
        dsym = "cblas_dgemm64_";
    } else if (auto fn = reinterpret_cast<dgemm32_fn>(dlsym(handle, "cblas_dgemm"))) {
        d32 = fn;
        dsym = "cblas_dgemm";
    }
    if (auto fn = reinterpret_cast<sgemm64_fn>(dlsym(handle, "scipy_cblas_sgemm64_"))) {
        s64 = fn;
        ssym = "scipy_cblas_sgemm64_";
    } else if (auto fn = reinterpret_cast<sgemm64_fn>(dlsym(handle, "cblas_sgemm64_"))) {
        s64 = fn;
        ssym = "cblas_sgemm64_";
    } else if (auto fn = reinterpret_cast<sgemm32_fn>(dlsym(handle, "cblas_sgemm"))) {
        s32 = fn;
        ssym = "cblas_sgemm";
    }
    if (d64 == nullptr && d32 == nullptr && s64 == nullptr && s32 == nullptr) {
        if (owns) {
            dlclose(handle);
        }
        return false;
    }
    g_blas.handle = handle;
    g_blas.owns_handle = owns;
    g_blas.sgemm64 = s64;
    g_blas.sgemm32 = s32;
    g_blas.dgemm64 = d64;
    g_blas.dgemm32 = d32;
    g_blas.library = name;
    g_blas.sgemm_symbol = ssym;
    g_blas.dgemm_symbol = dsym;
    if (dsym != "none" && ssym != "none") {
        g_blas.symbol = dsym + "+" + ssym;
    } else if (dsym != "none") {
        g_blas.symbol = dsym;
    } else {
        g_blas.symbol = ssym;
    }
    resolve_thread_controls_locked(handle);
    return true;
}

void resolve_default_locked() {
    // Symbols already exported in the process (for example if the Python
    // process linked a system BLAS globally).
    if (try_symbols_locked(RTLD_DEFAULT, false, "<process>")) {
        return;
    }
    const char* candidates[] = {
        "libopenblas.so",
        "libopenblas.so.0",
        "libblas.so",
        "libblas.so.3",
        "libcblas.so",
        "libcblas.so.3",
    };
    for (const char* name : candidates) {
        void* handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
        if (handle != nullptr) {
            if (try_symbols_locked(handle, true, name)) {
                return;
            }
        }
    }
}

int transpose_flag(GemmTranspose t) {
    return t == GemmTranspose::Trans ? CBLAS_TRANS : CBLAS_NO_TRANS;
}

template <typename T>
void fallback_gemm_impl(
    int m, int n, int k,
    GemmTranspose trans_a, GemmTranspose trans_b,
    T alpha, const T* a, int lda,
    const T* b, int ldb,
    T beta, T* c, int ldc) {
    // Row-oriented i-k-j loop: for each output row, stream over k and
    // accumulate into a contiguous row of C.  This gives the compiler a
    // vectorizable inner j-loop without temporary transposes.
    #pragma omp parallel for schedule(static) if (m * static_cast<long long>(n) * k > 50000)
    for (int i = 0; i < m; ++i) {
        T* crow = c + static_cast<std::size_t>(i) * ldc;
        if (beta == T(0)) {
            for (int j = 0; j < n; ++j) {
                crow[j] = T(0);
            }
        } else if (beta != T(1)) {
            for (int j = 0; j < n; ++j) {
                crow[j] *= beta;
            }
        }
        for (int p = 0; p < k; ++p) {
            T aip = trans_a == GemmTranspose::Trans
                        ? a[static_cast<std::size_t>(p) * lda + i]
                        : a[static_cast<std::size_t>(i) * lda + p];
            aip *= alpha;
            if (aip == T(0)) {
                continue;
            }
            if (trans_b == GemmTranspose::Trans) {
                // B stored as N x K; logical row p of B is column p.
                for (int j = 0; j < n; ++j) {
                    crow[j] += aip * b[static_cast<std::size_t>(j) * ldb + p];
                }
            } else {
                const T* brow = b + static_cast<std::size_t>(p) * ldb;
                for (int j = 0; j < n; ++j) {
                    crow[j] += aip * brow[j];
                }
            }
        }
    }
}

}  // namespace

void configure_blas(const std::string& library_path) {
    std::lock_guard<std::mutex> lock(g_blas_mutex);
    close_locked();
    if (library_path.empty()) {
        resolve_default_locked();
        return;
    }
    void* handle = dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        return;
    }
    try_symbols_locked(handle, true, library_path);
}

bool blas_available() {
    std::lock_guard<std::mutex> lock(g_blas_mutex);
    return has_any_gemm_locked();
}

std::string blas_info() {
    std::lock_guard<std::mutex> lock(g_blas_mutex);
    if (!has_any_gemm_locked()) {
        return "builtin-gemm";
    }
    return g_blas.library + ":" + g_blas.symbol;
}

std::string blas_symbol() {
    std::lock_guard<std::mutex> lock(g_blas_mutex);
    return g_blas.symbol;
}

bool set_blas_threads(int threads) {
    if (threads < 1) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_blas_mutex);
    if (g_blas.set_threads == nullptr) {
        return false;
    }
    g_blas.set_threads(threads);
    return true;
}

int blas_threads() {
    std::lock_guard<std::mutex> lock(g_blas_mutex);
    if (g_blas.get_threads == nullptr) {
        return -1;
    }
    return g_blas.get_threads();
}

bool blas_gemm(
    int m, int n, int k,
    GemmTranspose trans_a, GemmTranspose trans_b,
    double alpha, const double* a, int lda,
    const double* b, int ldb,
    double beta, double* c, int ldc) {
    dgemm32_fn fn32 = nullptr;
    dgemm64_fn fn64 = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_blas_mutex);
        fn32 = g_blas.dgemm32;
        fn64 = g_blas.dgemm64;
    }
    if (fn64 != nullptr) {
        fn64(CBLAS_ROW_MAJOR, transpose_flag(trans_a), transpose_flag(trans_b),
             static_cast<int64_t>(m), static_cast<int64_t>(n), static_cast<int64_t>(k),
             alpha, a, static_cast<int64_t>(lda), b, static_cast<int64_t>(ldb),
             beta, c, static_cast<int64_t>(ldc));
        return true;
    }
    if (fn32 != nullptr) {
        fn32(CBLAS_ROW_MAJOR, transpose_flag(trans_a), transpose_flag(trans_b),
             m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return true;
    }
    return false;
}

bool blas_gemm(
    int m, int n, int k,
    GemmTranspose trans_a, GemmTranspose trans_b,
    float alpha, const float* a, int lda,
    const float* b, int ldb,
    float beta, float* c, int ldc) {
    sgemm32_fn fn32 = nullptr;
    sgemm64_fn fn64 = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_blas_mutex);
        fn32 = g_blas.sgemm32;
        fn64 = g_blas.sgemm64;
    }
    if (fn64 != nullptr) {
        fn64(CBLAS_ROW_MAJOR, transpose_flag(trans_a), transpose_flag(trans_b),
             static_cast<int64_t>(m), static_cast<int64_t>(n), static_cast<int64_t>(k),
             alpha, a, static_cast<int64_t>(lda), b, static_cast<int64_t>(ldb),
             beta, c, static_cast<int64_t>(ldc));
        return true;
    }
    if (fn32 != nullptr) {
        fn32(CBLAS_ROW_MAJOR, transpose_flag(trans_a), transpose_flag(trans_b),
             m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return true;
    }
    return false;
}

void fallback_gemm(
    int m, int n, int k,
    GemmTranspose trans_a, GemmTranspose trans_b,
    double alpha, const double* a, int lda,
    const double* b, int ldb,
    double beta, double* c, int ldc) {
    fallback_gemm_impl<double>(m, n, k, trans_a, trans_b, alpha, a, lda, b, ldb, beta, c, ldc);
}

void fallback_gemm(
    int m, int n, int k,
    GemmTranspose trans_a, GemmTranspose trans_b,
    float alpha, const float* a, int lda,
    const float* b, int ldb,
    float beta, float* c, int ldc) {
    fallback_gemm_impl<float>(m, n, k, trans_a, trans_b, alpha, a, lda, b, ldb, beta, c, ldc);
}

void gemm(
    int m, int n, int k,
    GemmTranspose trans_a, GemmTranspose trans_b,
    double alpha, const double* a, int lda,
    const double* b, int ldb,
    double beta, double* c, int ldc) {
    if (m == 0 || n == 0) {
        return;
    }
    if (blas_gemm(m, n, k, trans_a, trans_b, alpha, a, lda, b, ldb, beta, c, ldc)) {
        return;
    }
    fallback_gemm(m, n, k, trans_a, trans_b, alpha, a, lda, b, ldb, beta, c, ldc);
}

void gemm(
    int m, int n, int k,
    GemmTranspose trans_a, GemmTranspose trans_b,
    float alpha, const float* a, int lda,
    const float* b, int ldb,
    float beta, float* c, int ldc) {
    if (m == 0 || n == 0) {
        return;
    }
    if (blas_gemm(m, n, k, trans_a, trans_b, alpha, a, lda, b, ldb, beta, c, ldc)) {
        return;
    }
    fallback_gemm(m, n, k, trans_a, trans_b, alpha, a, lda, b, ldb, beta, c, ldc);
}

}  // namespace neuralpy::cpu
