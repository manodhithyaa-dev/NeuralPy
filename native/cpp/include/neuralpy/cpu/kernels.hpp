#pragma once

#include <cstddef>
#include <cstdint>

namespace neuralpy::cpu {

// All kernels are templated on float or double and explicitly instantiated in
// kernels.cpp.  Scalars (losses / optimizer hyper-parameters) remain double.

// ------------------------------------------------------------------ dense
template <typename T>
void dense_forward(
    std::size_t m, std::size_t k, std::size_t n,
    const T* x, const T* weight, const T* bias,
    T* out);

template <typename T>
void dense_backward(
    std::size_t m, std::size_t k, std::size_t n,
    const T* grad, const T* x, const T* weight,
    T* weight_grad, T* bias_grad,
    bool overwrite_weight_grad, T* dx);

// ------------------------------------------------------------- activations
template <typename T>
void relu_forward(std::size_t n, const T* x, T* out, bool* mask);
template <typename T>
void relu_backward(std::size_t n, const T* grad, const bool* mask, T* out);

template <typename T>
void leaky_relu_forward(std::size_t n, const T* x, double alpha, T* out, T* slope);
template <typename T>
void leaky_relu_backward(std::size_t n, const T* grad, const T* slope, T* out);

template <typename T>
void sigmoid_forward(std::size_t n, const T* x, T* out);
template <typename T>
void sigmoid_backward(std::size_t n, const T* grad, const T* out, T* result);

template <typename T>
void tanh_forward(std::size_t n, const T* x, T* out);
template <typename T>
void tanh_backward(std::size_t n, const T* grad, const T* out, T* result);

template <typename T>
void gelu_forward(std::size_t n, const T* x, T* out, T* tanh_u);
template <typename T>
void gelu_backward(
    std::size_t n, const T* grad, const T* x, const T* tanh_u, T* out);

template <typename T>
void softmax_forward(std::size_t rows, std::size_t cols, const T* x, T* out);
template <typename T>
void softmax_backward(
    std::size_t rows, std::size_t cols, const T* grad, const T* out, T* result);

// ------------------------------------------------------------------ losses
template <typename T>
double mse_loss(std::size_t n, const T* pred, const T* target, T* grad);
template <typename T>
double mae_loss(std::size_t n, const T* pred, const T* target, T* grad);
template <typename T>
double huber_loss(
    std::size_t n, const T* pred, const T* target, double delta, T* grad);
template <typename T>
double binary_cross_entropy_loss(
    std::size_t n, const T* logits, const T* targets, T* grad);
template <typename T>
double cross_entropy_loss(
    std::size_t batch, std::size_t classes,
    const T* logits, const std::int64_t* labels,
    double label_smoothing, const T* class_weights,
    bool has_ignore_index, std::int64_t ignore_index,
    T* grad);

// -------------------------------------------------------------- optimizers
template <typename T>
void sgd_step(
    std::size_t n, T* data, const T* grad, T* buffer,
    double lr, double momentum, double dampening, bool nesterov,
    double weight_decay, bool first_step);

template <typename T>
void adam_step(
    std::size_t n, T* data, const T* grad,
    T* exp_avg, T* exp_avg_sq, T* max_exp_avg_sq,
    double lr, double beta1, double beta2, double eps, std::int64_t step,
    double weight_decay, bool coupled_weight_decay, double decay_factor,
    bool update_max, bool amsgrad);

template <typename T>
void rmsprop_step(
    std::size_t n, T* data, const T* grad,
    T* square_avg, T* grad_avg, T* momentum_buffer,
    double lr, double alpha, double eps, double momentum,
    bool centered, double weight_decay);

}  // namespace neuralpy::cpu
