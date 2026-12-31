#include "neuralpy/cuda/engine.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace neuralpy::cuda {
namespace {

#define NP_CUDA_CHECK(expr)                                                       \
    do {                                                                          \
        cudaError_t _err = (expr);                                                \
        if (_err != cudaSuccess) {                                                \
            throw std::runtime_error(std::string("CUDA error: ") +                 \
                                     cudaGetErrorString(_err) + " (" #expr ")");   \
        }                                                                         \
    } while (0)

#define NP_CUBLAS_CHECK(expr)                                                     \
    do {                                                                          \
        cublasStatus_t _st = (expr);                                              \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                       \
            throw std::runtime_error(std::string("cuBLAS error: status ") +       \
                                     std::to_string(static_cast<int>(_st)));      \
        }                                                                         \
    } while (0)

constexpr int kThreads = 256;

inline int blocks_for(std::int64_t n) {
    if (n <= 0) {
        return 0;
    }
    return static_cast<int>((n + kThreads - 1) / kThreads);
}

inline float* fptr(std::int64_t p) { return reinterpret_cast<float*>(p); }
inline const float* cfptr(std::int64_t p) { return reinterpret_cast<const float*>(p); }

// ------------------------------------------------------------ cublas handle
std::mutex g_cublas_mutex;
cublasHandle_t g_cublas = nullptr;
int g_cublas_device = -1;

cublasHandle_t cublas_handle() {
    int current = 0;
    NP_CUDA_CHECK(cudaGetDevice(&current));
    std::lock_guard<std::mutex> lock(g_cublas_mutex);
    if (g_cublas == nullptr || g_cublas_device != current) {
        if (g_cublas != nullptr) {
            cublasDestroy(g_cublas);
            g_cublas = nullptr;
        }
        NP_CUBLAS_CHECK(cublasCreate(&g_cublas));
        NP_CUBLAS_CHECK(cublasSetMathMode(g_cublas, CUBLAS_DEFAULT_MATH));
        g_cublas_device = current;
    }
    return g_cublas;
}

// Row-major GEMM: C[m,n] = alpha * op(A) * op(B) + beta * C.
enum class Op { N, T };

void gemm_rowmajor(int m, int n, int k, Op opA, Op opB,
                   const float* A, int lda, const float* B, int ldb,
                   float* C, int ldc, float alpha, float beta) {
    if (m == 0 || n == 0) {
        return;
    }
    cublasHandle_t h = cublas_handle();
    cublasOperation_t ta = opA == Op::T ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t tb = opB == Op::T ? CUBLAS_OP_T : CUBLAS_OP_N;
    NP_CUBLAS_CHECK(cublasSgemm(h, tb, ta, n, m, k, &alpha, B, ldb, A, lda, &beta, C, ldc));
}

// ------------------------------------------------------------- elementwise
__global__ void relu_fwd_kernel(const float* x, float* out, unsigned char* mask, std::int64_t n) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        bool keep = x[i] > 0.0f;
        mask[i] = keep ? 1 : 0;
        out[i] = x[i] * (keep ? 1.0f : 0.0f);
    }
}

__global__ void relu_bwd_kernel(const float* g, const unsigned char* mask, float* out, std::int64_t n) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = g[i] * (mask[i] ? 1.0f : 0.0f);
    }
}

__global__ void leaky_fwd_kernel(const float* x, float* out, float* slope, std::int64_t n, float alpha) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        float s = x[i] > 0.0f ? 1.0f : alpha;
        slope[i] = s;
        out[i] = x[i] * s;
    }
}

__global__ void leaky_bwd_kernel(const float* g, const float* slope, float* out, std::int64_t n) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = g[i] * slope[i];
    }
}

__device__ inline float sigmoid_f(float x) {
    return x >= 0.0f ? 1.0f / (1.0f + expf(-x)) : expf(x) / (1.0f + expf(x));
}

__global__ void sigmoid_fwd_kernel(const float* x, float* out, std::int64_t n) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = sigmoid_f(x[i]);
    }
}

__global__ void sigmoid_bwd_kernel(const float* g, const float* out, float* res, std::int64_t n) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        float o = out[i];
        res[i] = g[i] * o * (1.0f - o);
    }
}

__global__ void tanh_fwd_kernel(const float* x, float* out, std::int64_t n) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = tanhf(x[i]);
    }
}

__global__ void tanh_bwd_kernel(const float* g, const float* out, float* res, std::int64_t n) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        float o = out[i];
        res[i] = g[i] * (1.0f - o * o);
    }
}

__global__ void gelu_fwd_kernel(const float* x, float* out, float* tanh_u, std::int64_t n) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = 0.044715f;
        const float c = 0.7978845608028654f;  // sqrt(2/pi)
        float xi = x[i];
        float u = c * (xi + a * xi * xi * xi);
        float t = tanhf(u);
        tanh_u[i] = t;
        out[i] = 0.5f * xi * (1.0f + t);
    }
}

__global__ void gelu_bwd_kernel(const float* g, const float* x, const float* tanh_u, float* out, std::int64_t n) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = 0.044715f;
        const float c = 0.7978845608028654f;
        float xi = x[i];
        float t = tanh_u[i];
        float du_dx = c * (1.0f + 3.0f * a * xi * xi);
        float dy_dx = 0.5f * (1.0f + t) + 0.5f * xi * (1.0f - t * t) * du_dx;
        out[i] = g[i] * dy_dx;
    }
}

__global__ void softmax_fwd_kernel(const float* x, float* out, int cols) {
    int r = blockIdx.x;
    const float* xr = x + (std::int64_t)r * cols;
    float* orow = out + (std::int64_t)r * cols;
    float row_max = -INFINITY;
    bool poisoned = false;
    for (int j = 0; j < cols; ++j) {
        float v = xr[j];
        if (isnan(v) || (isinf(v) && v > 0.0f)) {
            poisoned = true;
        }
        if (!isnan(v) && v > row_max) {
            row_max = v;
        }
    }
    if (poisoned) {
        for (int j = 0; j < cols; ++j) {
            orow[j] = NAN;
        }
        return;
    }
    float safe = isfinite(row_max) ? row_max : 0.0f;
    float denom = 0.0f;
    for (int j = 0; j < cols; ++j) {
        float e = expf(xr[j] - safe);
        orow[j] = e;
        denom += e;
    }
    if (denom > 0.0f) {
        float inv = 1.0f / denom;
        for (int j = 0; j < cols; ++j) {
            orow[j] *= inv;
        }
    } else {
        for (int j = 0; j < cols; ++j) {
            orow[j] = 0.0f;
        }
    }
}

__global__ void softmax_bwd_kernel(const float* g, const float* out, float* res, int cols) {
    int r = blockIdx.x;
    const float* gr = g + (std::int64_t)r * cols;
    const float* orow = out + (std::int64_t)r * cols;
    float* rr = res + (std::int64_t)r * cols;
    float dot = 0.0f;
    for (int j = 0; j < cols; ++j) {
        dot += gr[j] * orow[j];
    }
    for (int j = 0; j < cols; ++j) {
        rr[j] = orow[j] * (gr[j] - dot);
    }
}

// ------------------------------------------------------------------- bias
__global__ void bias_add_kernel(float* out, const float* b, int m, int n) {
    std::int64_t idx = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    std::int64_t total = (std::int64_t)m * n;
    if (idx < total) {
        out[idx] += b[idx % n];
    }
}

__global__ void bias_grad_kernel(const float* g, float* bg, int m, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) {
        float s = 0.0f;
        for (int i = 0; i < m; ++i) {
            s += g[(std::int64_t)i * n + j];
        }
        bg[j] += s;
    }
}

void bias_add_launch(float* out, const float* b, int m, int n) {
    std::int64_t total = (std::int64_t)m * n;
    if (total > 0) {
        bias_add_kernel<<<blocks_for(total), kThreads>>>(out, b, m, n);
        NP_CUDA_CHECK(cudaGetLastError());
    }
}

void bias_grad_launch(float* bg, const float* g, int m, int n) {
    if (n > 0) {
        bias_grad_kernel<<<(n + kThreads - 1) / kThreads, kThreads>>>(g, bg, m, n);
        NP_CUDA_CHECK(cudaGetLastError());
    }
}

// ------------------------------------------------------------------ losses
__global__ void mse_kernel(const float* p, const float* t, float* g, double* total, std::int64_t n) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        float d = p[i] - t[i];
        atomicAdd(total, (double)d * (double)d);
    }
}

__global__ void mse_grad_kernel(const float* p, const float* t, float* g, std::int64_t n, float scale) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        g[i] = (p[i] - t[i]) * scale;
    }
}

__global__ void mae_kernel(const float* p, const float* t, double* total, std::int64_t n) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        atomicAdd(total, (double)fabsf(p[i] - t[i]));
    }
}

__global__ void mae_grad_kernel(const float* p, const float* t, float* g, std::int64_t n, float scale) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        float d = p[i] - t[i];
        float s = d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f);
        g[i] = s * scale;
    }
}

__global__ void huber_kernel(const float* p, const float* t, double* total, std::int64_t n, float delta) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        float d = p[i] - t[i];
        float ad = fabsf(d);
        float v = ad <= delta ? 0.5f * d * d : delta * (ad - 0.5f * delta);
        atomicAdd(total, (double)v);
    }
}

__global__ void huber_grad_kernel(const float* p, const float* t, float* g, std::int64_t n, float delta, float scale) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        float d = p[i] - t[i];
        float ad = fabsf(d);
        float s = d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f);
        float gg = ad <= delta ? d : delta * s;
        g[i] = gg * scale;
    }
}

__global__ void bce_kernel(const float* z, const float* t, double* total, std::int64_t n) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        float zi = z[i];
        float az = fabsf(zi);
        float ex = expf(-az);
        float term = (zi > 0.0f ? zi : 0.0f) + log1pf(ex) - t[i] * zi;
        atomicAdd(total, (double)term);
    }
}

__global__ void bce_grad_kernel(const float* z, const float* t, float* g, std::int64_t n, float inv_size) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i < n) {
        float zi = z[i];
        float ex = expf(-fabsf(zi));
        float sig = zi >= 0.0f ? 1.0f / (1.0f + ex) : ex / (1.0f + ex);
        g[i] = (sig - t[i]) * inv_size;
    }
}

// One block per row; block reduces over classes.
__global__ void ce_kernel(const float* z, const std::int64_t* labels, float* g,
                          double* total, int classes, float eps, float eps_over_c,
                          const float* weights, bool has_weights, bool has_ignore,
                          std::int64_t ignore_index, const float* denom_in) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    std::int64_t label = labels[row];
    bool valid = !(has_ignore && label == ignore_index);
    float* grow = g + (std::int64_t)row * classes;
    if (!valid) {
        for (int j = threadIdx.x; j < classes; j += blockDim.x) {
            grow[j] = 0.0f;
        }
        return;
    }
    float denom = *denom_in;
    float w = has_weights ? weights[label] : 1.0f;
    float row_scale = w / denom;
    if (row_scale == 0.0f) {
        for (int j = threadIdx.x; j < classes; j += blockDim.x) {
            grow[j] = 0.0f;
        }
        return;
    }
    const float* zrow = z + (std::int64_t)row * classes;
    float local_max = -INFINITY;
    for (int j = threadIdx.x; j < classes; j += blockDim.x) {
        local_max = fmaxf(local_max, zrow[j]);
    }
    sdata[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        }
        __syncthreads();
    }
    float row_max = sdata[0];
    __syncthreads();
    float local_sum = 0.0f;
    for (int j = threadIdx.x; j < classes; j += blockDim.x) {
        local_sum += expf(zrow[j] - row_max);
    }
    sdata[threadIdx.x] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }
    float sum_exp = sdata[0];
    float log_denom = logf(sum_exp);
    float log_selected = (zrow[label] - row_max) - log_denom;
    float per_sample = -log_selected;
    if (eps > 0.0f) {
        // sum over classes of (z_j - row_max) = shifted_sum
        float local_shift = 0.0f;
        for (int j = threadIdx.x; j < classes; j += blockDim.x) {
            local_shift += (zrow[j] - row_max);
        }
        sdata[threadIdx.x] = local_shift;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                sdata[threadIdx.x] += sdata[threadIdx.x + s];
            }
            __syncthreads();
        }
        float shifted_sum = sdata[0];
        float sum_log_p = shifted_sum - (float)classes * log_denom;
        per_sample = -(1.0f - eps) * log_selected - eps_over_c * sum_log_p;
    }
    if (threadIdx.x == 0) {
        atomicAdd(total, (double)(row_scale * per_sample));
    }
    float inv = row_scale / sum_exp;
    float eps_scale = eps_over_c * row_scale;
    float label_scale = (1.0f - eps) * row_scale;
    for (int j = threadIdx.x; j < classes; j += blockDim.x) {
        float gg = expf(zrow[j] - row_max) * inv - eps_scale;
        if (j == label) {
            gg -= label_scale;
        }
        grow[j] = gg;
    }
}

__global__ void ce_denom_kernel(const std::int64_t* labels, double* denom, int batch,
                                const float* weights, bool has_weights, bool has_ignore,
                                std::int64_t ignore_index) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < batch) {
        std::int64_t label = labels[i];
        bool valid = !(has_ignore && label == ignore_index);
        if (valid) {
            float w = has_weights ? weights[label] : 1.0f;
            atomicAdd(denom, (double)w);
        }
    }
}

// -------------------------------------------------------------- optimizers
__global__ void sgd_kernel(float* data, const float* grad, float* buf, std::int64_t n,
                           float lr, float momentum, float dampening, bool nesterov,
                           float weight_decay, bool first_step, bool has_buf) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float p = data[i];
    float g = grad[i];
    if (weight_decay > 0.0f) {
        g += weight_decay * p;
    }
    float update;
    if (momentum != 0.0f && has_buf) {
        float b;
        if (first_step) {
            b = g;
        } else {
            b = momentum * buf[i];
            b += (dampening == 0.0f) ? g : (1.0f - dampening) * g;
        }
        buf[i] = b;
        update = nesterov ? (b * momentum + g) : b;
    } else {
        update = g;
    }
    data[i] = p - lr * update;
}

__global__ void adam_kernel(float* data, const float* grad, float* m, float* v, float* vmax,
                            std::int64_t n, float beta1, float beta2, float one_m_b1,
                            float one_m_b2, float offset, float scale, float wd,
                            bool coupled, float decay_factor, bool update_max, bool amsgrad,
                            bool has_vmax) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float p = data[i];
    float g = grad[i];
    if (coupled && wd > 0.0f) {
        g += wd * p;
    }
    float mm = beta1 * m[i] + one_m_b1 * g;
    float vv = beta2 * v[i] + one_m_b2 * g * g;
    m[i] = mm;
    v[i] = vv;
    float denom;
    if (amsgrad && has_vmax) {
        float vm = update_max ? fmaxf(vmax[i], vv) : vv;
        vmax[i] = vm;
        denom = sqrtf(vm);
    } else {
        denom = sqrtf(vv);
    }
    float update = (mm / (denom + offset)) * scale;
    float p_new = (decay_factor != 1.0f) ? p * decay_factor : p;
    data[i] = p_new - update;
}

__global__ void rmsprop_kernel(float* data, const float* grad, float* sq, float* grad_avg,
                               float* buf, std::int64_t n, float lr, float alpha, float eps,
                               float momentum, bool centered, float wd, bool has_grad_avg,
                               bool has_buf) {
    std::int64_t i = blockIdx.x * (std::int64_t)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float p = data[i];
    float g = grad[i];
    if (wd > 0.0f) {
        g += wd * p;
    }
    float s = alpha * sq[i] + (1.0f - alpha) * g * g;
    sq[i] = s;
    float denom;
    if (centered && has_grad_avg) {
        float ga = alpha * grad_avg[i] + (1.0f - alpha) * g;
        grad_avg[i] = ga;
        float var = s - ga * ga;
        if (var < 0.0f) {
            var = 0.0f;
        }
        denom = sqrtf(var) + eps;
    } else {
        denom = sqrtf(s) + eps;
    }
    float update;
    if (momentum > 0.0f && has_buf) {
        float b = momentum * buf[i] + g / denom;
        buf[i] = b;
        update = lr * b;
    } else {
        update = lr * (g / denom);
    }
    data[i] = p - update;
}

// Reduce a device double to host (single value).
double read_double(double* device_ptr) {
    double host = 0.0;
    NP_CUDA_CHECK(cudaMemcpy(&host, device_ptr, sizeof(double), cudaMemcpyDeviceToHost));
    return host;
}

double* alloc_scalar_zero() {
    double* d = nullptr;
    NP_CUDA_CHECK(cudaMalloc(&d, sizeof(double)));
    NP_CUDA_CHECK(cudaMemset(d, 0, sizeof(double)));
    return d;
}

void free_scalar(double* d) {
    if (d != nullptr) {
        cudaFree(d);
    }
}

}  // namespace

// -------------------------------------------------------------------- device
int device_count() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        return 0;
    }
    return count;
}

void set_device(int index) {
    NP_CUDA_CHECK(cudaSetDevice(index));
}

void mem_info(std::size_t* free_bytes, std::size_t* total_bytes) {
    NP_CUDA_CHECK(cudaMemGetInfo(free_bytes, total_bytes));
}

void device_synchronize() {
    NP_CUDA_CHECK(cudaDeviceSynchronize());
}

int64_t malloc_bytes(std::size_t nbytes) {
    void* ptr = nullptr;
    NP_CUDA_CHECK(cudaMalloc(&ptr, nbytes == 0 ? 1 : nbytes));
    return reinterpret_cast<int64_t>(ptr);
}

void free_bytes(int64_t ptr) {
    if (ptr != 0) {
        cudaFree(reinterpret_cast<void*>(ptr));
    }
}

void upload(int64_t dst_device, std::uintptr_t src_host, std::size_t nbytes) {
    if (nbytes == 0) {
        return;
    }
    NP_CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(dst_device),
                             reinterpret_cast<const void*>(src_host), nbytes,
                             cudaMemcpyHostToDevice));
}

void download(std::uintptr_t dst_host, int64_t src_device, std::size_t nbytes) {
    if (nbytes == 0) {
        return;
    }
    NP_CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(dst_host),
                             reinterpret_cast<const void*>(src_device), nbytes,
                             cudaMemcpyDeviceToHost));
}

void memset_zero(int64_t dst_device, std::size_t nbytes) {
    if (nbytes == 0) {
        return;
    }
    NP_CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(dst_device), 0, nbytes));
}

// --------------------------------------------------------------------- dense
void dense_forward(int64_t x, int64_t w, int64_t b, int64_t out, int m, int k, int n, bool has_bias) {
    gemm_rowmajor(m, n, k, Op::N, Op::N, cfptr(x), k, cfptr(w), n, fptr(out), n, 1.0f, 0.0f);
    if (has_bias && b != 0 && m > 0 && n > 0) {
        bias_add_launch(fptr(out), cfptr(b), m, n);
    }
}

void dense_backward(int64_t g, int64_t x, int64_t w, int64_t wg, int64_t bg, int64_t dx,
                    int m, int k, int n, bool has_bias, bool overwrite_wg) {
    // weight_grad[k,n] (+)= x^T * grad
    if (k != 0 && n != 0) {
        gemm_rowmajor(k, n, m, Op::T, Op::N, cfptr(x), k, cfptr(g), n, fptr(wg), n,
                      1.0f, overwrite_wg ? 0.0f : 1.0f);
    }
    if (has_bias && bg != 0 && m > 0 && n > 0) {
        bias_grad_launch(fptr(bg), cfptr(g), m, n);
    }
    if (m != 0 && k != 0) {
        gemm_rowmajor(m, k, n, Op::N, Op::T, cfptr(g), n, cfptr(w), n, fptr(dx), k, 1.0f, 0.0f);
    }
}

// ------------------------------------------------------------- activations
void relu_forward(int64_t x, int64_t out, int64_t mask, std::int64_t n) {
    if (n <= 0) return;
    relu_fwd_kernel<<<blocks_for(n), kThreads>>>(cfptr(x), fptr(out),
                                                 reinterpret_cast<unsigned char*>(mask), n);
    NP_CUDA_CHECK(cudaGetLastError());
}

void relu_backward(int64_t g, int64_t mask, int64_t out, std::int64_t n) {
    if (n <= 0) return;
    relu_bwd_kernel<<<blocks_for(n), kThreads>>>(cfptr(g),
                                                 reinterpret_cast<const unsigned char*>(mask),
                                                 fptr(out), n);
    NP_CUDA_CHECK(cudaGetLastError());
}

void leaky_relu_forward(int64_t x, int64_t out, int64_t slope, std::int64_t n, float alpha) {
    if (n <= 0) return;
    leaky_fwd_kernel<<<blocks_for(n), kThreads>>>(cfptr(x), fptr(out), fptr(slope), n, alpha);
    NP_CUDA_CHECK(cudaGetLastError());
}

void leaky_relu_backward(int64_t g, int64_t slope, int64_t out, std::int64_t n) {
    if (n <= 0) return;
    leaky_bwd_kernel<<<blocks_for(n), kThreads>>>(cfptr(g), cfptr(slope), fptr(out), n);
    NP_CUDA_CHECK(cudaGetLastError());
}

void sigmoid_forward(int64_t x, int64_t out, std::int64_t n) {
    if (n <= 0) return;
    sigmoid_fwd_kernel<<<blocks_for(n), kThreads>>>(cfptr(x), fptr(out), n);
    NP_CUDA_CHECK(cudaGetLastError());
}

void sigmoid_backward(int64_t g, int64_t out, int64_t res, std::int64_t n) {
    if (n <= 0) return;
    sigmoid_bwd_kernel<<<blocks_for(n), kThreads>>>(cfptr(g), cfptr(out), fptr(res), n);
    NP_CUDA_CHECK(cudaGetLastError());
}

void tanh_forward(int64_t x, int64_t out, std::int64_t n) {
    if (n <= 0) return;
    tanh_fwd_kernel<<<blocks_for(n), kThreads>>>(cfptr(x), fptr(out), n);
    NP_CUDA_CHECK(cudaGetLastError());
}

void tanh_backward(int64_t g, int64_t out, int64_t res, std::int64_t n) {
    if (n <= 0) return;
    tanh_bwd_kernel<<<blocks_for(n), kThreads>>>(cfptr(g), cfptr(out), fptr(res), n);
    NP_CUDA_CHECK(cudaGetLastError());
}

void gelu_forward(int64_t x, int64_t out, int64_t tanh_u, std::int64_t n) {
    if (n <= 0) return;
    gelu_fwd_kernel<<<blocks_for(n), kThreads>>>(cfptr(x), fptr(out), fptr(tanh_u), n);
    NP_CUDA_CHECK(cudaGetLastError());
}

void gelu_backward(int64_t g, int64_t x, int64_t tanh_u, int64_t out, std::int64_t n) {
    if (n <= 0) return;
    gelu_bwd_kernel<<<blocks_for(n), kThreads>>>(cfptr(g), cfptr(x), cfptr(tanh_u), fptr(out), n);
    NP_CUDA_CHECK(cudaGetLastError());
}

void softmax_forward(int64_t x, int64_t out, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return;
    softmax_fwd_kernel<<<rows, 1>>>(cfptr(x), fptr(out), cols);
    NP_CUDA_CHECK(cudaGetLastError());
}

void softmax_backward(int64_t g, int64_t out, int64_t res, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return;
    softmax_bwd_kernel<<<rows, 1>>>(cfptr(g), cfptr(out), fptr(res), cols);
    NP_CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------ losses
double mse_loss(int64_t p, int64_t t, int64_t g, std::int64_t n) {
    double* total = alloc_scalar_zero();
    mse_kernel<<<blocks_for(n), kThreads>>>(cfptr(p), cfptr(t), fptr(g), total, n);
    NP_CUDA_CHECK(cudaGetLastError());
    double sum = read_double(total);
    free_scalar(total);
    float scale = (float)(2.0 / (double)n);
    mse_grad_kernel<<<blocks_for(n), kThreads>>>(cfptr(p), cfptr(t), fptr(g), n, scale);
    NP_CUDA_CHECK(cudaGetLastError());
    return sum / (double)n;
}

double mae_loss(int64_t p, int64_t t, int64_t g, std::int64_t n) {
    double* total = alloc_scalar_zero();
    mae_kernel<<<blocks_for(n), kThreads>>>(cfptr(p), cfptr(t), total, n);
    NP_CUDA_CHECK(cudaGetLastError());
    double sum = read_double(total);
    free_scalar(total);
    float scale = (float)(1.0 / (double)n);
    mae_grad_kernel<<<blocks_for(n), kThreads>>>(cfptr(p), cfptr(t), fptr(g), n, scale);
    NP_CUDA_CHECK(cudaGetLastError());
    return sum / (double)n;
}

double huber_loss(int64_t p, int64_t t, int64_t g, std::int64_t n, float delta) {
    double* total = alloc_scalar_zero();
    huber_kernel<<<blocks_for(n), kThreads>>>(cfptr(p), cfptr(t), total, n, delta);
    NP_CUDA_CHECK(cudaGetLastError());
    double sum = read_double(total);
    free_scalar(total);
    float scale = (float)(1.0 / (double)n);
    huber_grad_kernel<<<blocks_for(n), kThreads>>>(cfptr(p), cfptr(t), fptr(g), n, delta, scale);
    NP_CUDA_CHECK(cudaGetLastError());
    return sum / (double)n;
}

double binary_cross_entropy_loss(int64_t z, int64_t t, int64_t g, std::int64_t n) {
    double* total = alloc_scalar_zero();
    bce_kernel<<<blocks_for(n), kThreads>>>(cfptr(z), cfptr(t), total, n);
    NP_CUDA_CHECK(cudaGetLastError());
    double sum = read_double(total);
    free_scalar(total);
    float inv = (float)(1.0 / (double)n);
    bce_grad_kernel<<<blocks_for(n), kThreads>>>(cfptr(z), cfptr(t), fptr(g), n, inv);
    NP_CUDA_CHECK(cudaGetLastError());
    return sum / (double)n;
}

double cross_entropy_loss(int64_t z, int64_t labels, int64_t g, int batch, int classes,
                          float label_smoothing, int64_t class_weights, bool has_weights,
                          bool has_ignore, int64_t ignore_index) {
    double* denom = alloc_scalar_zero();
    ce_denom_kernel<<<blocks_for(batch), kThreads>>>(
        reinterpret_cast<const std::int64_t*>(labels), denom, batch, cfptr(class_weights),
        has_weights, has_ignore, ignore_index);
    NP_CUDA_CHECK(cudaGetLastError());
    double denom_host = read_double(denom);
    if (!(denom_host > 0.0)) {
        free_scalar(denom);
        throw std::invalid_argument("no valid (non-ignored) samples or weights sum to zero");
    }
    // Keep denom on device for the row kernel.
    float* denom_dev = nullptr;
    NP_CUDA_CHECK(cudaMalloc(&denom_dev, sizeof(float)));
    float denom_f = (float)denom_host;
    NP_CUDA_CHECK(cudaMemcpy(denom_dev, &denom_f, sizeof(float), cudaMemcpyHostToDevice));

    double* total = alloc_scalar_zero();
    int threads = 256;
    std::size_t shmem = threads * sizeof(float);
    float eps = label_smoothing;
    float eps_over_c = label_smoothing / (float)classes;
    ce_kernel<<<batch, threads, shmem>>>(
        cfptr(z), reinterpret_cast<const std::int64_t*>(labels), fptr(g), total, classes,
        eps, eps_over_c, cfptr(class_weights), has_weights, has_ignore, ignore_index, denom_dev);
    NP_CUDA_CHECK(cudaGetLastError());
    double sum = read_double(total);
    cudaFree(denom_dev);
    free_scalar(denom);
    free_scalar(total);
    return sum;
}

// -------------------------------------------------------------- optimizers
void sgd_step(int64_t data, int64_t grad, int64_t buf, std::int64_t n, float lr, float momentum,
              float dampening, bool nesterov, float weight_decay, bool first_step, bool has_buf) {
    if (n <= 0) return;
    sgd_kernel<<<blocks_for(n), kThreads>>>(fptr(data), cfptr(grad), fptr(buf), n, lr, momentum,
                                            dampening, nesterov, weight_decay, first_step, has_buf);
    NP_CUDA_CHECK(cudaGetLastError());
}

void adam_step(int64_t data, int64_t grad, int64_t m, int64_t v, int64_t vmax, std::int64_t n,
               float lr, float beta1, float beta2, float eps, int64_t step,
               float weight_decay, bool coupled_weight_decay, float decay_factor,
               bool update_max, bool amsgrad, bool has_vmax) {
    if (n <= 0) return;
    double bias1 = 1.0 - std::pow((double)beta1, (double)step);
    double bias2 = 1.0 - std::pow((double)beta2, (double)step);
    double sqrt_bias2 = std::sqrt(bias2);
    float offset = (float)(eps * sqrt_bias2);
    float scale = (float)((double)lr * sqrt_bias2 / bias1);
    adam_kernel<<<blocks_for(n), kThreads>>>(fptr(data), cfptr(grad), fptr(m), fptr(v),
                                             fptr(vmax), n, beta1, beta2, 1.0f - beta1,
                                             1.0f - beta2, offset, scale, weight_decay,
                                             coupled_weight_decay, decay_factor, update_max,
                                             amsgrad, has_vmax);
    NP_CUDA_CHECK(cudaGetLastError());
}

void rmsprop_step(int64_t data, int64_t grad, int64_t sq, int64_t grad_avg, int64_t buf,
                  std::int64_t n, float lr, float alpha, float eps, float momentum,
                  bool centered, float weight_decay, bool has_grad_avg, bool has_buf) {
    if (n <= 0) return;
    rmsprop_kernel<<<blocks_for(n), kThreads>>>(fptr(data), cfptr(grad), fptr(sq), fptr(grad_avg),
                                                fptr(buf), n, lr, alpha, eps, momentum, centered,
                                                weight_decay, has_grad_avg, has_buf);
    NP_CUDA_CHECK(cudaGetLastError());
}

}  // namespace neuralpy::cuda
