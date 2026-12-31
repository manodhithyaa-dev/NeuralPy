#pragma once

#include <cstddef>
#include <cstdint>

// NeuralPy CUDA execution engine (float32 compute).
//
// All compute entry points operate on raw device pointers passed as
// ``int64_t`` handles so the Python layer can manage allocation through the
// memory pool.  Host<->device copies are explicit (``upload``/``download``),
// which keeps transfer scheduling under the caller's control.

namespace neuralpy::cuda {

int device_count();
void set_device(int index);
void mem_info(std::size_t* free_bytes, std::size_t* total_bytes);
void device_synchronize();

// Device allocation (bypasses the pool; the pool lives in Python).
int64_t malloc_bytes(std::size_t nbytes);
void free_bytes(int64_t ptr);

// Byte-wise host<->device copies.
void upload(int64_t dst_device, std::uintptr_t src_host, std::size_t nbytes);
void download(std::uintptr_t dst_host, int64_t src_device, std::size_t nbytes);
void memset_zero(int64_t dst_device, std::size_t nbytes);

// ------------------------------------------------------------------- dense
void dense_forward(int64_t x, int64_t w, int64_t b, int64_t out,
                   int m, int k, int n, bool has_bias);
void dense_backward(int64_t g, int64_t x, int64_t w, int64_t wg, int64_t bg, int64_t dx,
                    int m, int k, int n, bool has_bias, bool overwrite_wg);

// ------------------------------------------------------------- activations
void relu_forward(int64_t x, int64_t out, int64_t mask, int64_t n);
void relu_backward(int64_t g, int64_t mask, int64_t out, int64_t n);
void leaky_relu_forward(int64_t x, int64_t out, int64_t slope, int64_t n, float alpha);
void leaky_relu_backward(int64_t g, int64_t slope, int64_t out, int64_t n);
void sigmoid_forward(int64_t x, int64_t out, int64_t n);
void sigmoid_backward(int64_t g, int64_t out, int64_t res, int64_t n);
void tanh_forward(int64_t x, int64_t out, int64_t n);
void tanh_backward(int64_t g, int64_t out, int64_t res, int64_t n);
void gelu_forward(int64_t x, int64_t out, int64_t tanh_u, int64_t n);
void gelu_backward(int64_t g, int64_t x, int64_t tanh_u, int64_t out, int64_t n);
void softmax_forward(int64_t x, int64_t out, int rows, int cols);
void softmax_backward(int64_t g, int64_t out, int64_t res, int rows, int cols);

// ------------------------------------------------------------------ losses
double mse_loss(int64_t p, int64_t t, int64_t g, int64_t n);
double mae_loss(int64_t p, int64_t t, int64_t g, int64_t n);
double huber_loss(int64_t p, int64_t t, int64_t g, int64_t n, float delta);
double binary_cross_entropy_loss(int64_t z, int64_t t, int64_t g, int64_t n);
double cross_entropy_loss(int64_t z, int64_t labels, int64_t g, int batch, int classes,
                          float label_smoothing, int64_t class_weights, bool has_weights,
                          bool has_ignore, int64_t ignore_index);

// -------------------------------------------------------------- optimizers
void sgd_step(int64_t data, int64_t grad, int64_t buf, int64_t n, float lr, float momentum,
              float dampening, bool nesterov, float weight_decay, bool first_step, bool has_buf);
void adam_step(int64_t data, int64_t grad, int64_t m, int64_t v, int64_t vmax, int64_t n,
               float lr, float beta1, float beta2, float eps, int64_t step,
               float weight_decay, bool coupled_weight_decay, float decay_factor,
               bool update_max, bool amsgrad, bool has_vmax);
void rmsprop_step(int64_t data, int64_t grad, int64_t sq, int64_t grad_avg, int64_t buf, int64_t n,
                  float lr, float alpha, float eps, float momentum, bool centered,
                  float weight_decay, bool has_grad_avg, bool has_buf);

}  // namespace neuralpy::cuda
