#include "neuralpy/cpu/kernels.hpp"

#include "neuralpy/cpu/blas.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#ifdef NEURALPY_HAS_OPENMP
#include <omp.h>
#endif

namespace neuralpy::cpu {
namespace {

template <typename T>
constexpr T kGeluA() {
    return static_cast<T>(0.044715);
}

template <typename T>
inline T gelu_c() {
    return static_cast<T>(std::sqrt(2.0 / 3.141592653589793238462643383279502884));
}

template <typename T>
inline T sigmoid_value(T x) {
    if (x >= T(0)) {
        return T(1) / (T(1) + std::exp(-x));
    }
    const T e = std::exp(x);
    return e / (T(1) + e);
}

template <typename T>
inline T sign_nonzero(T x) {
    return (x > T(0)) ? T(1) : (x < T(0) ? T(-1) : T(0));
}

}  // namespace

// ------------------------------------------------------------------ dense
template <typename T>
void dense_forward(
    std::size_t m, std::size_t k, std::size_t n,
    const T* x, const T* weight, const T* bias,
    T* out) {
    if (m == 0 || n == 0) {
        return;
    }
    gemm(
        static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
        GemmTranspose::NoTrans, GemmTranspose::NoTrans,
        T(1), x, static_cast<int>(k),
        weight, static_cast<int>(n),
        T(0), out, static_cast<int>(n));
    if (bias != nullptr) {
        #pragma omp parallel for schedule(static) if (m * n > 4096)
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(m); ++i) {
            T* row = out + static_cast<std::size_t>(i) * n;
            for (std::size_t j = 0; j < n; ++j) {
                row[j] += bias[j];
            }
        }
    }
}

template <typename T>
void dense_backward(
    std::size_t m, std::size_t k, std::size_t n,
    const T* grad, const T* x, const T* weight,
    T* weight_grad, T* bias_grad,
    bool overwrite_weight_grad, T* dx) {
    // weight_grad[k, n] (+)= x^T[k, m] @ grad[m, n]
    if (k != 0 && n != 0) {
        gemm(
            static_cast<int>(k), static_cast<int>(n), static_cast<int>(m),
            GemmTranspose::Trans, GemmTranspose::NoTrans,
            T(1), x, static_cast<int>(k),
            grad, static_cast<int>(n),
            overwrite_weight_grad ? T(0) : T(1),
            weight_grad, static_cast<int>(n));
    }
    if (bias_grad != nullptr) {
        // Parallel column reduction reduces each row into a per-thread partial
        // buffer and accumulates once, avoiding a serial m*n loop.
        if (m * n > 65536) {
            const int max_threads =
#ifdef NEURALPY_HAS_OPENMP
                omp_get_max_threads();
#else
                1;
#endif
            std::vector<T> partial(static_cast<std::size_t>(max_threads) * n, T(0));
            #pragma omp parallel
            {
                int tid =
#ifdef NEURALPY_HAS_OPENMP
                    omp_get_thread_num();
#else
                    0;
#endif
                T* local = partial.data() + static_cast<std::size_t>(tid) * n;
                #pragma omp for schedule(static)
                for (std::int64_t i = 0; i < static_cast<std::int64_t>(m); ++i) {
                    const T* row = grad + static_cast<std::size_t>(i) * n;
                    for (std::size_t j = 0; j < n; ++j) {
                        local[j] += row[j];
                    }
                }
            }
            for (int t = 0; t < max_threads; ++t) {
                const T* local = partial.data() + static_cast<std::size_t>(t) * n;
                for (std::size_t j = 0; j < n; ++j) {
                    bias_grad[j] += local[j];
                }
            }
        } else {
            for (std::size_t i = 0; i < m; ++i) {
                const T* row = grad + i * n;
                for (std::size_t j = 0; j < n; ++j) {
                    bias_grad[j] += row[j];
                }
            }
        }
    }
    // dx[m, k] = grad[m, n] @ weight^T[n, k]
    if (m != 0 && k != 0) {
        gemm(
            static_cast<int>(m), static_cast<int>(k), static_cast<int>(n),
            GemmTranspose::NoTrans, GemmTranspose::Trans,
            T(1), grad, static_cast<int>(n),
            weight, static_cast<int>(n),
            T(0), dx, static_cast<int>(k));
    }
}

// ------------------------------------------------------------- activations
template <typename T>
void relu_forward(std::size_t n, const T* x, T* out, bool* mask) {
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const bool keep = x[i] > T(0);
        mask[i] = keep;
        // Match ``x * mask`` from the reference path (including NaN/inf and
        // negative-zero behaviour).
        out[i] = x[i] * (keep ? T(1) : T(0));
    }
}

template <typename T>
void relu_backward(std::size_t n, const T* grad, const bool* mask, T* out) {
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        out[i] = grad[i] * (mask[i] ? T(1) : T(0));
    }
}

template <typename T>
void leaky_relu_forward(
    std::size_t n, const T* x, double alpha, T* out, T* slope) {
    const T alpha_t = static_cast<T>(alpha);
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const T s = x[i] > T(0) ? T(1) : alpha_t;
        slope[i] = s;
        out[i] = x[i] * s;
    }
}

template <typename T>
void leaky_relu_backward(
    std::size_t n, const T* grad, const T* slope, T* out) {
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        out[i] = grad[i] * slope[i];
    }
}

template <typename T>
void sigmoid_forward(std::size_t n, const T* x, T* out) {
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        out[i] = sigmoid_value(x[i]);
    }
}

template <typename T>
void sigmoid_backward(
    std::size_t n, const T* grad, const T* out, T* result) {
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const T o = out[i];
        result[i] = grad[i] * o * (T(1) - o);
    }
}

template <typename T>
void tanh_forward(std::size_t n, const T* x, T* out) {
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        out[i] = std::tanh(x[i]);
    }
}

template <typename T>
void tanh_backward(
    std::size_t n, const T* grad, const T* out, T* result) {
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const T o = out[i];
        result[i] = grad[i] * (T(1) - o * o);
    }
}

template <typename T>
void gelu_forward(std::size_t n, const T* x, T* out, T* tanh_u) {
    const T a = kGeluA<T>();
    const T c = gelu_c<T>();
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const T xi = x[i];
        const T u = c * (xi + a * xi * xi * xi);
        const T t = std::tanh(u);
        tanh_u[i] = t;
        out[i] = T(0.5) * xi * (T(1) + t);
    }
}

template <typename T>
void gelu_backward(
    std::size_t n, const T* grad, const T* x, const T* tanh_u, T* out) {
    const T a = kGeluA<T>();
    const T c = gelu_c<T>();
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const T xi = x[i];
        const T t = tanh_u[i];
        const T du_dx = c * (T(1) + T(3) * a * xi * xi);
        const T dy_dx = T(0.5) * (T(1) + t) + T(0.5) * xi * (T(1) - t * t) * du_dx;
        out[i] = grad[i] * dy_dx;
    }
}

template <typename T>
void softmax_forward(std::size_t rows, std::size_t cols, const T* x, T* out) {
    if (cols == 0) {
        return;
    }
    #pragma omp parallel for schedule(static) if (rows * cols > 8192)
    for (std::int64_t r = 0; r < static_cast<std::int64_t>(rows); ++r) {
        const T* xr = x + static_cast<std::size_t>(r) * cols;
        T* orow = out + static_cast<std::size_t>(r) * cols;
        T row_max = -std::numeric_limits<T>::infinity();
        bool poisoned = false;
        for (std::size_t j = 0; j < cols; ++j) {
            const T v = xr[j];
            if (std::isnan(v) || (std::isinf(v) && v > T(0))) {
                poisoned = true;
            }
            if (!std::isnan(v) && v > row_max) {
                row_max = v;
            }
        }
        if (poisoned) {
            const T nan = std::numeric_limits<T>::quiet_NaN();
            for (std::size_t j = 0; j < cols; ++j) {
                orow[j] = nan;
            }
            continue;
        }
        const T safe_max = std::isfinite(row_max) ? row_max : T(0);
        T denom = T(0);
        for (std::size_t j = 0; j < cols; ++j) {
            const T e = std::exp(xr[j] - safe_max);
            orow[j] = e;
            denom += e;
        }
        if (denom > T(0)) {
            const T inv = T(1) / denom;
            for (std::size_t j = 0; j < cols; ++j) {
                orow[j] *= inv;
            }
        } else {
            for (std::size_t j = 0; j < cols; ++j) {
                orow[j] = T(0);
            }
        }
    }
}

template <typename T>
void softmax_backward(
    std::size_t rows, std::size_t cols,
    const T* grad, const T* out, T* result) {
    if (cols == 0) {
        return;
    }
    #pragma omp parallel for schedule(static) if (rows * cols > 8192)
    for (std::int64_t r = 0; r < static_cast<std::int64_t>(rows); ++r) {
        const std::size_t offset = static_cast<std::size_t>(r) * cols;
        const T* gr = grad + offset;
        const T* orow = out + offset;
        T* rr = result + offset;
        T dot = T(0);
        for (std::size_t j = 0; j < cols; ++j) {
            dot += gr[j] * orow[j];
        }
        for (std::size_t j = 0; j < cols; ++j) {
            rr[j] = orow[j] * (gr[j] - dot);
        }
    }
}

// ------------------------------------------------------------------ losses
template <typename T>
double mse_loss(std::size_t n, const T* pred, const T* target, T* grad) {
    if (n == 0) {
        throw std::invalid_argument("mse loss received empty batch");
    }
    double total = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:total) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const T diff = pred[i] - target[i];
        total += static_cast<double>(diff) * static_cast<double>(diff);
    }
    const double loss = total / static_cast<double>(n);
    const T scale = static_cast<T>(2.0 / static_cast<double>(n));
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        grad[i] = (pred[i] - target[i]) * scale;
    }
    return loss;
}

template <typename T>
double mae_loss(std::size_t n, const T* pred, const T* target, T* grad) {
    if (n == 0) {
        throw std::invalid_argument("mae loss received empty batch");
    }
    double total = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:total) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        total += static_cast<double>(std::abs(pred[i] - target[i]));
    }
    const double loss = total / static_cast<double>(n);
    const T scale = static_cast<T>(1.0 / static_cast<double>(n));
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const T diff = pred[i] - target[i];
        grad[i] = sign_nonzero(diff) * scale;
    }
    return loss;
}

template <typename T>
double huber_loss(
    std::size_t n, const T* pred, const T* target, double delta, T* grad) {
    if (n == 0) {
        throw std::invalid_argument("huber loss received empty batch");
    }
    const T delta_t = static_cast<T>(delta);
    double total = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:total) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const T diff = pred[i] - target[i];
        const T abs_d = std::abs(diff);
        const T value = (abs_d <= delta_t)
                            ? (T(0.5) * diff * diff)
                            : (delta_t * (abs_d - T(0.5) * delta_t));
        total += static_cast<double>(value);
    }
    const double loss = total / static_cast<double>(n);
    const T scale = static_cast<T>(1.0 / static_cast<double>(n));
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const T diff = pred[i] - target[i];
        const T abs_d = std::abs(diff);
        const T g = (abs_d <= delta_t) ? diff : (delta_t * sign_nonzero(diff));
        grad[i] = g * scale;
    }
    return loss;
}

template <typename T>
double binary_cross_entropy_loss(
    std::size_t n, const T* logits, const T* targets, T* grad) {
    if (n == 0) {
        throw std::invalid_argument("binary cross entropy received empty batch");
    }
    double total = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:total) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const T z = logits[i];
        const T abs_z = std::abs(z);
        const T ex = std::exp(-abs_z);
        T term = (z > T(0)) ? z : T(0);
        term += std::log1p(ex);
        term -= targets[i] * z;
        total += static_cast<double>(term);
    }
    const double size = static_cast<double>(n);
    const double loss = total / size;
    const T inv_size = static_cast<T>(1.0 / size);
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const T z = logits[i];
        const T ex = std::exp(-std::abs(z));
        const T sig = (z >= T(0)) ? (T(1) / (T(1) + ex)) : (ex / (T(1) + ex));
        grad[i] = (sig - targets[i]) * inv_size;
    }
    return loss;
}

template <typename T>
double cross_entropy_loss(
    std::size_t batch, std::size_t classes,
    const T* logits, const std::int64_t* labels,
    double label_smoothing, const T* class_weights,
    bool has_ignore_index, std::int64_t ignore_index,
    T* grad) {
    if (batch == 0 || classes == 0) {
        throw std::invalid_argument("cross entropy received empty logits");
    }
    if (!(label_smoothing >= 0.0 && label_smoothing < 1.0)) {
        throw std::invalid_argument("label_smoothing must be in [0, 1)");
    }
    if (class_weights != nullptr) {
        for (std::size_t c = 0; c < classes; ++c) {
            if (!std::isfinite(class_weights[c]) || class_weights[c] < T(0)) {
                throw std::invalid_argument("class_weights must be finite and non-negative");
            }
        }
    }
    const T eps = static_cast<T>(label_smoothing);
    const T eps_over_classes = eps / static_cast<T>(classes);
    T denom = T(0);
    for (std::size_t i = 0; i < batch; ++i) {
        const std::int64_t label = labels[i];
        const bool valid = !(has_ignore_index && label == ignore_index);
        if (!valid) {
            continue;
        }
        if (label < 0 || static_cast<std::size_t>(label) >= classes) {
            throw std::invalid_argument("cross entropy labels out of range");
        }
        const T w = class_weights != nullptr
                        ? class_weights[static_cast<std::size_t>(label)]
                        : T(1);
        denom += w;
    }
    if (!(denom > T(0)) || !std::isfinite(denom)) {
        throw std::invalid_argument(
            "no valid (non-ignored) samples in batch or weights sum to zero");
    }
    for (std::size_t i = 0; i < batch * classes; ++i) {
        if (!std::isfinite(logits[i])) {
            // Let the reference implementation handle documented NaN/inf
            // logits conventions rather than approximating them here.
            throw std::invalid_argument("cross entropy logits must be finite");
        }
    }

    double loss = 0.0;
    #ifdef NEURALPY_HAS_OPENMP
    const bool use_parallel = batch * classes > 16384;
    #pragma omp parallel if (use_parallel)
    {
        std::vector<T> exps(classes);
        double local_loss = 0.0;
        #pragma omp for schedule(static)
        for (std::int64_t ri = 0; ri < static_cast<std::int64_t>(batch); ++ri) {
            const std::size_t i = static_cast<std::size_t>(ri);
            const std::int64_t label = labels[i];
            const bool valid = !(has_ignore_index && label == ignore_index);
            T* grow = grad + i * classes;
            if (!valid) {
                for (std::size_t j = 0; j < classes; ++j) {
                    grow[j] = T(0);
                }
                continue;
            }
            const std::size_t lab = static_cast<std::size_t>(label);
            const T w = class_weights != nullptr ? class_weights[lab] : T(1);
            const T row_scale = w / denom;
            if (row_scale == T(0)) {
                for (std::size_t j = 0; j < classes; ++j) {
                    grow[j] = T(0);
                }
                continue;
            }
            const T* zrow = logits + i * classes;
            T row_max = -std::numeric_limits<T>::infinity();
            for (std::size_t j = 0; j < classes; ++j) {
                if (zrow[j] > row_max) {
                    row_max = zrow[j];
                }
            }
            T sum_exp = T(0);
            T shifted_sum = T(0);
            for (std::size_t j = 0; j < classes; ++j) {
                const T shifted = zrow[j] - row_max;
                shifted_sum += shifted;
                const T e = std::exp(shifted);
                exps[j] = e;
                sum_exp += e;
            }
            const T log_denom = std::log(sum_exp);
            const T log_selected = (zrow[lab] - row_max) - log_denom;
            T per_sample = -log_selected;
            if (eps > T(0)) {
                const T sum_log_p = shifted_sum - static_cast<T>(classes) * log_denom;
                per_sample = -(T(1) - eps) * log_selected - eps_over_classes * sum_log_p;
            }
            local_loss += static_cast<double>(row_scale * per_sample);
            const T inv = row_scale / sum_exp;
            const T eps_scale = eps_over_classes * row_scale;
            const T label_scale = (T(1) - eps) * row_scale;
            for (std::size_t j = 0; j < classes; ++j) {
                T g = exps[j] * inv - eps_scale;
                if (j == lab) {
                    g -= label_scale;
                }
                grow[j] = g;
            }
        }
        #pragma omp atomic
        loss += local_loss;
    }
    #else
    std::vector<T> exps(classes);
    for (std::size_t i = 0; i < batch; ++i) {
        const std::int64_t label = labels[i];
        const bool valid = !(has_ignore_index && label == ignore_index);
        T* grow = grad + i * classes;
        if (!valid) {
            for (std::size_t j = 0; j < classes; ++j) {
                grow[j] = T(0);
            }
            continue;
        }
        const std::size_t lab = static_cast<std::size_t>(label);
        const T w = class_weights != nullptr ? class_weights[lab] : T(1);
        const T row_scale = w / denom;
        if (row_scale == T(0)) {
            for (std::size_t j = 0; j < classes; ++j) {
                grow[j] = T(0);
            }
            continue;
        }
        const T* zrow = logits + i * classes;
        T row_max = -std::numeric_limits<T>::infinity();
        for (std::size_t j = 0; j < classes; ++j) {
            if (zrow[j] > row_max) {
                row_max = zrow[j];
            }
        }
        T sum_exp = T(0);
        T shifted_sum = T(0);
        for (std::size_t j = 0; j < classes; ++j) {
            const T shifted = zrow[j] - row_max;
            shifted_sum += shifted;
            const T e = std::exp(shifted);
            exps[j] = e;
            sum_exp += e;
        }
        const T log_denom = std::log(sum_exp);
        const T log_selected = (zrow[lab] - row_max) - log_denom;
        T per_sample = -log_selected;
        if (eps > T(0)) {
            const T sum_log_p = shifted_sum - static_cast<T>(classes) * log_denom;
            per_sample = -(T(1) - eps) * log_selected - eps_over_classes * sum_log_p;
        }
        loss += static_cast<double>(row_scale * per_sample);
        const T inv = row_scale / sum_exp;
        const T eps_scale = eps_over_classes * row_scale;
        const T label_scale = (T(1) - eps) * row_scale;
        for (std::size_t j = 0; j < classes; ++j) {
            T g = exps[j] * inv - eps_scale;
            if (j == lab) {
                g -= label_scale;
            }
            grow[j] = g;
        }
    }
    #endif
    return loss;
}

// -------------------------------------------------------------- optimizers
template <typename T>
void sgd_step(
    std::size_t n, T* data, const T* grad, T* buffer,
    double lr, double momentum, double dampening, bool nesterov,
    double weight_decay, bool first_step) {
    if (momentum != 0.0 && buffer == nullptr) {
        throw std::invalid_argument("sgd momentum requires a momentum buffer");
    }
    const bool use_momentum = momentum != 0.0;
    const T lr_t = static_cast<T>(lr);
    const T mom_t = static_cast<T>(momentum);
    const T damp_t = static_cast<T>(dampening);
    const T one_minus_dampening = T(1) - damp_t;
    const T wd_t = static_cast<T>(weight_decay);
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const T p = data[i];
        T g = grad[i];
        if (weight_decay > 0.0) {
            g += wd_t * p;
        }
        T update;
        if (use_momentum) {
            T b;
            if (first_step) {
                b = g;
            } else {
                b = mom_t * buffer[i];
                if (dampening == 0.0) {
                    b += g;
                } else {
                    b += one_minus_dampening * g;
                }
            }
            buffer[i] = b;
            if (nesterov) {
                update = b * mom_t + g;
            } else {
                update = b;
            }
        } else {
            update = g;
        }
        if (lr == 1.0) {
            data[i] = p - update;
        } else {
            data[i] = p - lr_t * update;
        }
    }
}

template <typename T>
void adam_step(
    std::size_t n, T* data, const T* grad,
    T* exp_avg, T* exp_avg_sq, T* max_exp_avg_sq,
    double lr, double beta1, double beta2, double eps, std::int64_t step,
    double weight_decay, bool coupled_weight_decay, double decay_factor,
    bool update_max, bool amsgrad) {
    if (step < 1) {
        throw std::invalid_argument("adam step must be >= 1");
    }
    if (amsgrad && max_exp_avg_sq == nullptr) {
        throw std::invalid_argument("amsgrad requires max_exp_avg_sq buffer");
    }
    const double bias1 = 1.0 - std::pow(beta1, static_cast<double>(step));
    const double bias2 = 1.0 - std::pow(beta2, static_cast<double>(step));
    const double sqrt_bias2 = std::sqrt(bias2);
    const double offset = eps * sqrt_bias2;
    const double scale = lr * sqrt_bias2 / bias1;
    const T beta1_t = static_cast<T>(beta1);
    const T beta2_t = static_cast<T>(beta2);
    const T one_minus_beta1 = T(1) - beta1_t;
    const T one_minus_beta2 = T(1) - beta2_t;
    const T wd_t = static_cast<T>(weight_decay);
    const T offset_t = static_cast<T>(offset);
    const T scale_t = static_cast<T>(scale);
    const T decay_t = static_cast<T>(decay_factor);
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const T p = data[i];
        T g = grad[i];
        if (coupled_weight_decay && weight_decay > 0.0) {
            g += wd_t * p;
        }
        const T m = beta1_t * exp_avg[i] + one_minus_beta1 * g;
        const T v = beta2_t * exp_avg_sq[i] + one_minus_beta2 * g * g;
        exp_avg[i] = m;
        exp_avg_sq[i] = v;
        T denom;
        if (amsgrad) {
            T vmax;
            if (update_max) {
                vmax = std::max(max_exp_avg_sq[i], v);
            } else {
                vmax = v;
            }
            max_exp_avg_sq[i] = vmax;
            denom = std::sqrt(vmax);
        } else {
            denom = std::sqrt(v);
        }
        const T update = (m / (denom + offset_t)) * scale_t;
        T p_new = p;
        if (decay_factor != 1.0) {
            p_new *= decay_t;
        }
        p_new -= update;
        data[i] = p_new;
    }
}

template <typename T>
void rmsprop_step(
    std::size_t n, T* data, const T* grad,
    T* square_avg, T* grad_avg, T* momentum_buffer,
    double lr, double alpha, double eps, double momentum,
    bool centered, double weight_decay) {
    if (centered && grad_avg == nullptr) {
        throw std::invalid_argument("centered rmsprop requires grad_avg buffer");
    }
    if (momentum > 0.0 && momentum_buffer == nullptr) {
        throw std::invalid_argument("rmsprop momentum requires a momentum buffer");
    }
    const T lr_t = static_cast<T>(lr);
    const T alpha_t = static_cast<T>(alpha);
    const T eps_t = static_cast<T>(eps);
    const T mom_t = static_cast<T>(momentum);
    const T wd_t = static_cast<T>(weight_decay);
    const T one_minus_alpha = T(1) - alpha_t;
    const bool use_momentum = momentum > 0.0;
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const T p = data[i];
        T g = grad[i];
        if (weight_decay > 0.0) {
            g += wd_t * p;
        }
        const T sq = alpha_t * square_avg[i] + one_minus_alpha * g * g;
        square_avg[i] = sq;
        T denom;
        if (centered) {
            const T ga = alpha_t * grad_avg[i] + one_minus_alpha * g;
            grad_avg[i] = ga;
            T var = sq - ga * ga;
            if (var < T(0)) {
                var = T(0);
            }
            denom = std::sqrt(var) + eps_t;
        } else {
            denom = std::sqrt(sq) + eps_t;
        }
        T update;
        if (use_momentum) {
            const T b = mom_t * momentum_buffer[i] + g / denom;
            momentum_buffer[i] = b;
            update = lr_t * b;
        } else {
            update = lr_t * (g / denom);
        }
        data[i] = p - update;
    }
}

// ------------------------------------------------------- explicit instances
#define NEURALPY_INSTANTIATE(T)                                               \
    template void dense_forward<T>(                                           \
        std::size_t, std::size_t, std::size_t, const T*, const T*, const T*,  \
        T*);                                                                  \
    template void dense_backward<T>(                                          \
        std::size_t, std::size_t, std::size_t, const T*, const T*, const T*,  \
        T*, T*, bool, T*);                                                    \
    template void relu_forward<T>(std::size_t, const T*, T*, bool*);          \
    template void relu_backward<T>(std::size_t, const T*, const bool*, T*);   \
    template void leaky_relu_forward<T>(                                      \
        std::size_t, const T*, double, T*, T*);                               \
    template void leaky_relu_backward<T>(std::size_t, const T*, const T*, T*);\
    template void sigmoid_forward<T>(std::size_t, const T*, T*);              \
    template void sigmoid_backward<T>(std::size_t, const T*, const T*, T*);   \
    template void tanh_forward<T>(std::size_t, const T*, T*);                 \
    template void tanh_backward<T>(std::size_t, const T*, const T*, T*);      \
    template void gelu_forward<T>(std::size_t, const T*, T*, T*);             \
    template void gelu_backward<T>(                                           \
        std::size_t, const T*, const T*, const T*, T*);                       \
    template void softmax_forward<T>(std::size_t, std::size_t, const T*, T*); \
    template void softmax_backward<T>(                                        \
        std::size_t, std::size_t, const T*, const T*, T*);                    \
    template double mse_loss<T>(std::size_t, const T*, const T*, T*);         \
    template double mae_loss<T>(std::size_t, const T*, const T*, T*);         \
    template double huber_loss<T>(                                            \
        std::size_t, const T*, const T*, double, T*);                         \
    template double binary_cross_entropy_loss<T>(                             \
        std::size_t, const T*, const T*, T*);                                 \
    template double cross_entropy_loss<T>(                                    \
        std::size_t, std::size_t, const T*, const std::int64_t*, double,      \
        const T*, bool, std::int64_t, T*);                                    \
    template void sgd_step<T>(                                                \
        std::size_t, T*, const T*, T*, double, double, double, bool, double,  \
        bool);                                                                \
    template void adam_step<T>(                                               \
        std::size_t, T*, const T*, T*, T*, T*, double, double, double,        \
        double, std::int64_t, double, bool, double, bool, bool);              \
    template void rmsprop_step<T>(                                            \
        std::size_t, T*, const T*, T*, T*, T*, double, double, double,        \
        double, bool, double);

NEURALPY_INSTANTIATE(float)
NEURALPY_INSTANTIATE(double)
#undef NEURALPY_INSTANTIATE

}  // namespace neuralpy::cpu
