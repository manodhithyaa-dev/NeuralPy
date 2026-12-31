#include "neuralpy/cpu/blas.hpp"
#include "neuralpy/cpu/kernels.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef NEURALPY_HAS_OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

namespace {

// The native engine is templated on the floating point type.  Bindings accept
// either a C-contiguous float32 or float64 NumPy array and dispatch to the
// matching instantiation; mixed precision is rejected so callers never get a
// silent upcast/downcast.

enum class DType { F32, F64 };

struct TypedArray {
    py::array array;
    DType dtype;

    bool is_f32() const { return dtype == DType::F32; }
    std::size_t size() const { return static_cast<std::size_t>(array.size()); }
    int ndim() const { return static_cast<int>(array.ndim()); }
    py::ssize_t shape(int i) const { return array.shape(i); }
    const void* data() const { return array.data(); }
    void* mutable_data() const { return const_cast<py::array&>(array).mutable_data(); }
};

std::vector<py::ssize_t> dims_of(const py::array& arr) {
    std::vector<py::ssize_t> dims;
    dims.reserve(static_cast<std::size_t>(arr.ndim()));
    for (py::ssize_t i = 0; i < arr.ndim(); ++i) {
        dims.push_back(arr.shape(i));
    }
    return dims;
}

DType classify(py::handle h, const char* name) {
    if (!py::isinstance<py::array>(h)) {
        throw py::type_error(std::string(name) + " must be a NumPy ndarray");
    }
    py::array arr = py::reinterpret_borrow<py::array>(h);
    // Compare NumPy type numbers rather than dtype object identity: NumPy 2.x
    // may hand out distinct dtype instances for equivalent types.
    const int num = arr.dtype().normalized_num();
    if (num == py::dtype::of<float>().normalized_num()) {
        return DType::F32;
    }
    if (num == py::dtype::of<double>().normalized_num()) {
        return DType::F64;
    }
    throw py::type_error(
        std::string(name) + " must be a float32 or float64 array, got " +
        std::string(py::str(arr.dtype())));
}

TypedArray require_float(py::handle h, const char* name, int ndim = -1, bool writeable = false) {
    DType dt = classify(h, name);
    py::array arr = py::reinterpret_borrow<py::array>(h);
    if ((arr.flags() & py::array::c_style) == 0) {
        throw py::type_error(std::string(name) + " must be a C-contiguous array");
    }
    if (ndim >= 0 && arr.ndim() != ndim) {
        throw py::value_error(std::string(name) + " has wrong number of dimensions");
    }
    if (writeable && !arr.writeable()) {
        throw py::value_error(std::string(name) + " must be writeable");
    }
    return TypedArray{arr, dt};
}

std::optional<TypedArray> optional_float(
    const py::object& obj, const char* name, int ndim = -1, bool writeable = false) {
    if (obj.is_none()) {
        return std::nullopt;
    }
    return require_float(obj, name, ndim, writeable);
}

py::array_t<bool> require_bool(py::handle h, const char* name) {
    if (!py::isinstance<py::array>(h)) {
        throw py::type_error(std::string(name) + " must be a NumPy ndarray");
    }
    py::array_t<bool, py::array::c_style> arr = py::reinterpret_borrow<py::array_t<bool, py::array::c_style>>(h);
    if (arr.dtype().normalized_num() != py::dtype::of<bool>().normalized_num()) {
        throw py::type_error(std::string(name) + " must be a bool array");
    }
    return arr;
}

py::array_t<std::int64_t, py::array::c_style> require_int64(py::handle h, const char* name, int ndim = -1) {
    if (!py::isinstance<py::array>(h)) {
        throw py::type_error(std::string(name) + " must be a NumPy ndarray");
    }
    py::array_t<std::int64_t, py::array::c_style> arr =
        py::reinterpret_borrow<py::array_t<std::int64_t, py::array::c_style>>(h);
    if (arr.dtype().normalized_num() != py::dtype::of<std::int64_t>().normalized_num()) {
        throw py::type_error(std::string(name) + " must be an int64 array");
    }
    if (ndim >= 0 && arr.ndim() != ndim) {
        throw py::value_error(std::string(name) + " has wrong number of dimensions");
    }
    return arr;
}

void require_same_dtype(const TypedArray& a, const TypedArray& b, const char* what) {
    if (a.dtype != b.dtype) {
        throw py::type_error(std::string(what) + ": dtype mismatch");
    }
}

void require_same_shape(const py::array& a, const py::array& b, const char* what) {
    if (a.ndim() != b.ndim()) {
        throw py::value_error(std::string(what) + ": shape mismatch");
    }
    for (py::ssize_t i = 0; i < a.ndim(); ++i) {
        if (a.shape(i) != b.shape(i)) {
            throw py::value_error(std::string(what) + ": shape mismatch");
        }
    }
}

py::array empty_like_typed(const TypedArray& like) {
    return py::array(like.array.dtype(), dims_of(like.array));
}

// ------------------------------------------------------------- dispatch glue
// C++17-compatible type dispatch: the callable receives a value tag whose
// ``type`` alias names the kernel's floating point type.
template <typename T>
struct TypeTag {
    using type = T;
};

template <typename Fn>
auto dispatch(DType dt, Fn&& fn) {
    if (dt == DType::F32) {
        return fn(TypeTag<float>{});
    }
    return fn(TypeTag<double>{});
}

py::dict info() {
    py::dict d;
    d["name"] = "neuralpy-native-cpu";
    d["version"] = "0.2.0";
#ifdef __VERSION__
    d["compiler"] = std::string("g++ ") + __VERSION__;
#else
    d["compiler"] = "unknown";
#endif
#ifdef NEURALPY_HAS_OPENMP
    d["openmp"] = true;
    d["active_threads"] = omp_get_max_threads();
#else
    d["openmp"] = false;
    d["active_threads"] = 1;
#endif
    d["blas"] = ::neuralpy::cpu::blas_info();
    d["blas_available"] = ::neuralpy::cpu::blas_available();
    d["blas_symbol"] = ::neuralpy::cpu::blas_symbol();
    d["blas_threads"] = ::neuralpy::cpu::blas_threads();
    d["dtypes"] = py::make_tuple("float32", "float64");
    d["operations"] = py::make_tuple(
        "dense", "relu", "leaky_relu", "sigmoid", "tanh", "gelu", "softmax",
        "mse", "mae", "huber", "cross_entropy", "binary_cross_entropy",
        "sgd", "adam", "adamw", "rmsprop");
    d["dense_backend"] = ::neuralpy::cpu::blas_available() ? "cblas" : "builtin-gemm";
    return d;
}

void configure_blas(const std::string& library_path) {
    ::neuralpy::cpu::configure_blas(library_path);
}

bool set_blas_threads(int threads) {
    if (threads < 1) {
        throw py::value_error("threads must be >= 1");
    }
    return ::neuralpy::cpu::set_blas_threads(threads);
}

int get_blas_threads() {
    return ::neuralpy::cpu::blas_threads();
}

void set_num_threads(int threads) {
    if (threads < 1) {
        throw py::value_error("threads must be >= 1");
    }
#ifdef NEURALPY_HAS_OPENMP
    omp_set_num_threads(threads);
#else
    (void)threads;
#endif
}

int get_num_threads() {
#ifdef NEURALPY_HAS_OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// ------------------------------------------------------------------ dense
py::array dense_forward(const py::object& x_obj, const py::object& w_obj, const py::object& b_obj) {
    TypedArray x = require_float(x_obj, "dense input", 2);
    TypedArray w = require_float(w_obj, "dense weight", 2);
    auto b = optional_float(b_obj, "dense bias", 1);
    require_same_dtype(x, w, "dense input/weight");
    if (b.has_value()) {
        require_same_dtype(x, *b, "dense bias");
    }
    const std::size_t m = static_cast<std::size_t>(x.shape(0));
    const std::size_t k = static_cast<std::size_t>(x.shape(1));
    const std::size_t n = static_cast<std::size_t>(w.shape(1));
    if (static_cast<std::size_t>(w.shape(0)) != k) {
        throw py::value_error("dense input/weight shapes do not match");
    }
    if (b.has_value() && static_cast<std::size_t>(b->shape(0)) != n) {
        throw py::value_error("dense bias shape does not match weight");
    }
    py::array out(x.array.dtype(), {static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(n)});
    if (m != 0 && n != 0) {
        py::gil_scoped_release release;
        dispatch(x.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            const T* bptr = b.has_value() ? static_cast<const T*>(b->data()) : nullptr;
            ::neuralpy::cpu::dense_forward<T>(
                m, k, n, static_cast<const T*>(x.data()), static_cast<const T*>(w.data()),
                bptr, static_cast<T*>(out.mutable_data()));
        });
    }
    return out;
}

py::array dense_backward(
    const py::object& grad_obj, const py::object& x_obj, const py::object& w_obj,
    const py::object& wg_obj, const py::object& bg_obj, bool overwrite_weight_grad) {
    TypedArray grad = require_float(grad_obj, "dense grad", 2);
    TypedArray x = require_float(x_obj, "dense input", 2);
    TypedArray w = require_float(w_obj, "dense weight", 2);
    TypedArray wg = require_float(wg_obj, "dense weight_grad", 2, true);
    auto bg = optional_float(bg_obj, "dense bias_grad", 1, true);
    require_same_dtype(grad, x, "dense grad/input");
    require_same_dtype(grad, w, "dense grad/weight");
    require_same_dtype(grad, wg, "dense grad/weight_grad");
    if (bg.has_value()) {
        require_same_dtype(grad, *bg, "dense grad/bias_grad");
    }
    const std::size_t m = static_cast<std::size_t>(x.shape(0));
    const std::size_t k = static_cast<std::size_t>(x.shape(1));
    const std::size_t n = static_cast<std::size_t>(w.shape(1));
    if (static_cast<std::size_t>(grad.shape(0)) != m ||
        static_cast<std::size_t>(grad.shape(1)) != n ||
        static_cast<std::size_t>(w.shape(0)) != k) {
        throw py::value_error("dense backward shapes do not match");
    }
    if (static_cast<std::size_t>(wg.shape(0)) != k ||
        static_cast<std::size_t>(wg.shape(1)) != n) {
        throw py::value_error("dense weight_grad shape does not match weight");
    }
    if (bg.has_value() && static_cast<std::size_t>(bg->shape(0)) != n) {
        throw py::value_error("dense bias_grad shape does not match weight");
    }
    py::array dx(grad.array.dtype(), {static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(k)});
    py::gil_scoped_release release;
    dispatch(grad.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
        T* bgptr = bg.has_value() ? static_cast<T*>(bg->mutable_data()) : nullptr;
        ::neuralpy::cpu::dense_backward<T>(
            m, k, n, static_cast<const T*>(grad.data()), static_cast<const T*>(x.data()),
            static_cast<const T*>(w.data()), static_cast<T*>(wg.mutable_data()), bgptr,
            overwrite_weight_grad, static_cast<T*>(dx.mutable_data()));
    });
    return dx;
}

// ------------------------------------------------------------- activations
py::tuple relu_forward(const py::object& x_obj) {
    TypedArray x = require_float(x_obj, "relu input");
    py::array out = empty_like_typed(x);
    py::array_t<bool, py::array::c_style> mask(dims_of(x.array));
    if (x.size() != 0) {
        py::gil_scoped_release release;
        dispatch(x.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            ::neuralpy::cpu::relu_forward<T>(
                x.size(), static_cast<const T*>(x.data()), static_cast<T*>(out.mutable_data()),
                mask.mutable_data());
        });
    }
    return py::make_tuple(out, mask);
}

py::array relu_backward(const py::object& grad_obj, const py::object& mask_obj) {
    TypedArray grad = require_float(grad_obj, "relu grad");
    py::array_t<bool, py::array::c_style> mask = require_bool(mask_obj, "relu mask");
    require_same_shape(grad.array, mask, "relu backward");
    py::array out = empty_like_typed(grad);
    if (grad.size() != 0) {
        py::gil_scoped_release release;
        dispatch(grad.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            ::neuralpy::cpu::relu_backward<T>(
                grad.size(), static_cast<const T*>(grad.data()), mask.data(),
                static_cast<T*>(out.mutable_data()));
        });
    }
    return out;
}

py::tuple leaky_relu_forward(const py::object& x_obj, double alpha) {
    TypedArray x = require_float(x_obj, "leaky_relu input");
    py::array out = empty_like_typed(x);
    py::array slope = empty_like_typed(x);
    if (x.size() != 0) {
        py::gil_scoped_release release;
        dispatch(x.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            ::neuralpy::cpu::leaky_relu_forward<T>(
                x.size(), static_cast<const T*>(x.data()), alpha,
                static_cast<T*>(out.mutable_data()), static_cast<T*>(slope.mutable_data()));
        });
    }
    return py::make_tuple(out, slope);
}

py::array leaky_relu_backward(const py::object& grad_obj, const py::object& slope_obj) {
    TypedArray grad = require_float(grad_obj, "leaky_relu grad");
    TypedArray slope = require_float(slope_obj, "leaky_relu slope");
    require_same_dtype(grad, slope, "leaky_relu grad/slope");
    require_same_shape(grad.array, slope.array, "leaky_relu backward");
    py::array out = empty_like_typed(grad);
    if (grad.size() != 0) {
        py::gil_scoped_release release;
        dispatch(grad.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            ::neuralpy::cpu::leaky_relu_backward<T>(
                grad.size(), static_cast<const T*>(grad.data()),
                static_cast<const T*>(slope.data()), static_cast<T*>(out.mutable_data()));
        });
    }
    return out;
}

py::array sigmoid_forward(const py::object& x_obj) {
    TypedArray x = require_float(x_obj, "sigmoid input");
    py::array out = empty_like_typed(x);
    if (x.size() != 0) {
        py::gil_scoped_release release;
        dispatch(x.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            ::neuralpy::cpu::sigmoid_forward<T>(
                x.size(), static_cast<const T*>(x.data()), static_cast<T*>(out.mutable_data()));
        });
    }
    return out;
}

py::array sigmoid_backward(const py::object& grad_obj, const py::object& out_obj) {
    TypedArray grad = require_float(grad_obj, "sigmoid grad");
    TypedArray out = require_float(out_obj, "sigmoid output");
    require_same_dtype(grad, out, "sigmoid grad/output");
    require_same_shape(grad.array, out.array, "sigmoid backward");
    py::array result = empty_like_typed(grad);
    if (grad.size() != 0) {
        py::gil_scoped_release release;
        dispatch(grad.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            ::neuralpy::cpu::sigmoid_backward<T>(
                grad.size(), static_cast<const T*>(grad.data()),
                static_cast<const T*>(out.data()), static_cast<T*>(result.mutable_data()));
        });
    }
    return result;
}

py::array tanh_forward(const py::object& x_obj) {
    TypedArray x = require_float(x_obj, "tanh input");
    py::array out = empty_like_typed(x);
    if (x.size() != 0) {
        py::gil_scoped_release release;
        dispatch(x.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            ::neuralpy::cpu::tanh_forward<T>(
                x.size(), static_cast<const T*>(x.data()), static_cast<T*>(out.mutable_data()));
        });
    }
    return out;
}

py::array tanh_backward(const py::object& grad_obj, const py::object& out_obj) {
    TypedArray grad = require_float(grad_obj, "tanh grad");
    TypedArray out = require_float(out_obj, "tanh output");
    require_same_dtype(grad, out, "tanh grad/output");
    require_same_shape(grad.array, out.array, "tanh backward");
    py::array result = empty_like_typed(grad);
    if (grad.size() != 0) {
        py::gil_scoped_release release;
        dispatch(grad.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            ::neuralpy::cpu::tanh_backward<T>(
                grad.size(), static_cast<const T*>(grad.data()),
                static_cast<const T*>(out.data()), static_cast<T*>(result.mutable_data()));
        });
    }
    return result;
}

py::tuple gelu_forward(const py::object& x_obj) {
    TypedArray x = require_float(x_obj, "gelu input");
    py::array out = empty_like_typed(x);
    py::array tanh_u = empty_like_typed(x);
    if (x.size() != 0) {
        py::gil_scoped_release release;
        dispatch(x.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            ::neuralpy::cpu::gelu_forward<T>(
                x.size(), static_cast<const T*>(x.data()), static_cast<T*>(out.mutable_data()),
                static_cast<T*>(tanh_u.mutable_data()));
        });
    }
    return py::make_tuple(out, tanh_u);
}

py::array gelu_backward(
    const py::object& grad_obj, const py::object& x_obj, const py::object& tanh_u_obj) {
    TypedArray grad = require_float(grad_obj, "gelu grad");
    TypedArray x = require_float(x_obj, "gelu input");
    TypedArray tanh_u = require_float(tanh_u_obj, "gelu tanh_u");
    require_same_dtype(grad, x, "gelu grad/input");
    require_same_dtype(grad, tanh_u, "gelu grad/tanh_u");
    require_same_shape(grad.array, x.array, "gelu backward");
    require_same_shape(grad.array, tanh_u.array, "gelu backward");
    py::array out = empty_like_typed(grad);
    if (grad.size() != 0) {
        py::gil_scoped_release release;
        dispatch(grad.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            ::neuralpy::cpu::gelu_backward<T>(
                grad.size(), static_cast<const T*>(grad.data()),
                static_cast<const T*>(x.data()), static_cast<const T*>(tanh_u.data()),
                static_cast<T*>(out.mutable_data()));
        });
    }
    return out;
}

py::array softmax_forward(const py::object& x_obj) {
    TypedArray x = require_float(x_obj, "softmax input");
    if (x.ndim() < 1 || x.size() == 0) {
        throw py::value_error("softmax requires a non-empty array with at least one dimension");
    }
    py::array out = empty_like_typed(x);
    const std::size_t cols = static_cast<std::size_t>(x.shape(x.ndim() - 1));
    const std::size_t rows = x.size() / cols;
    py::gil_scoped_release release;
    dispatch(x.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
        ::neuralpy::cpu::softmax_forward<T>(
            rows, cols, static_cast<const T*>(x.data()), static_cast<T*>(out.mutable_data()));
    });
    return out;
}

py::array softmax_backward(const py::object& grad_obj, const py::object& out_obj) {
    TypedArray grad = require_float(grad_obj, "softmax grad");
    TypedArray out = require_float(out_obj, "softmax output");
    require_same_dtype(grad, out, "softmax grad/output");
    require_same_shape(grad.array, out.array, "softmax backward");
    if (out.ndim() < 1 || out.size() == 0) {
        throw py::value_error("softmax backward requires a non-empty array");
    }
    py::array result = empty_like_typed(out);
    const std::size_t cols = static_cast<std::size_t>(out.shape(out.ndim() - 1));
    const std::size_t rows = out.size() / cols;
    py::gil_scoped_release release;
    dispatch(out.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
        ::neuralpy::cpu::softmax_backward<T>(
            rows, cols, static_cast<const T*>(grad.data()),
            static_cast<const T*>(out.data()), static_cast<T*>(result.mutable_data()));
    });
    return result;
}

// ------------------------------------------------------------------ losses
py::tuple mse_loss(const py::object& p_obj, const py::object& t_obj) {
    TypedArray p = require_float(p_obj, "mse prediction");
    TypedArray t = require_float(t_obj, "mse target");
    require_same_dtype(p, t, "mse");
    require_same_shape(p.array, t.array, "mse");
    if (p.size() == 0) {
        throw py::value_error("mse requires a non-empty array");
    }
    py::array grad = empty_like_typed(p);
    double loss = 0.0;
    {
        py::gil_scoped_release release;
        dispatch(p.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            loss = ::neuralpy::cpu::mse_loss<T>(
                p.size(), static_cast<const T*>(p.data()), static_cast<const T*>(t.data()),
                static_cast<T*>(grad.mutable_data()));
        });
    }
    return py::make_tuple(loss, grad);
}

py::tuple mae_loss(const py::object& p_obj, const py::object& t_obj) {
    TypedArray p = require_float(p_obj, "mae prediction");
    TypedArray t = require_float(t_obj, "mae target");
    require_same_dtype(p, t, "mae");
    require_same_shape(p.array, t.array, "mae");
    if (p.size() == 0) {
        throw py::value_error("mae requires a non-empty array");
    }
    py::array grad = empty_like_typed(p);
    double loss = 0.0;
    {
        py::gil_scoped_release release;
        dispatch(p.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            loss = ::neuralpy::cpu::mae_loss<T>(
                p.size(), static_cast<const T*>(p.data()), static_cast<const T*>(t.data()),
                static_cast<T*>(grad.mutable_data()));
        });
    }
    return py::make_tuple(loss, grad);
}

py::tuple huber_loss(const py::object& p_obj, const py::object& t_obj, double delta) {
    TypedArray p = require_float(p_obj, "huber prediction");
    TypedArray t = require_float(t_obj, "huber target");
    require_same_dtype(p, t, "huber");
    require_same_shape(p.array, t.array, "huber");
    if (p.size() == 0) {
        throw py::value_error("huber requires a non-empty array");
    }
    if (!(delta > 0.0) || !std::isfinite(delta)) {
        throw py::value_error("huber delta must be positive and finite");
    }
    py::array grad = empty_like_typed(p);
    double loss = 0.0;
    {
        py::gil_scoped_release release;
        dispatch(p.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            loss = ::neuralpy::cpu::huber_loss<T>(
                p.size(), static_cast<const T*>(p.data()), static_cast<const T*>(t.data()),
                delta, static_cast<T*>(grad.mutable_data()));
        });
    }
    return py::make_tuple(loss, grad);
}

py::tuple binary_cross_entropy_loss(const py::object& z_obj, const py::object& t_obj) {
    TypedArray z = require_float(z_obj, "bce prediction");
    TypedArray t = require_float(t_obj, "bce target");
    require_same_dtype(z, t, "binary cross entropy");
    require_same_shape(z.array, t.array, "binary cross entropy");
    if (z.size() == 0) {
        throw py::value_error("binary cross entropy requires a non-empty array");
    }
    py::array grad = empty_like_typed(z);
    double loss = 0.0;
    {
        py::gil_scoped_release release;
        dispatch(z.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            loss = ::neuralpy::cpu::binary_cross_entropy_loss<T>(
                z.size(), static_cast<const T*>(z.data()), static_cast<const T*>(t.data()),
                static_cast<T*>(grad.mutable_data()));
        });
    }
    return py::make_tuple(loss, grad);
}

py::tuple cross_entropy_loss(
    const py::object& z_obj, const py::object& labels_obj,
    double label_smoothing, const py::object& class_weights_obj,
    const py::object& ignore_index_obj) {
    TypedArray z = require_float(z_obj, "cross_entropy logits", 2);
    py::array_t<std::int64_t, py::array::c_style> labels =
        require_int64(labels_obj, "cross_entropy labels", 1);
    const std::size_t batch = static_cast<std::size_t>(z.shape(0));
    const std::size_t classes = static_cast<std::size_t>(z.shape(1));
    if (batch == 0 || classes == 0 ||
        static_cast<std::size_t>(labels.shape(0)) != batch) {
        throw py::value_error("cross entropy shape mismatch");
    }
    auto weights = optional_float(class_weights_obj, "cross_entropy class_weights", 1);
    if (weights.has_value()) {
        require_same_dtype(z, *weights, "cross_entropy class_weights");
        if (static_cast<std::size_t>(weights->shape(0)) != classes) {
            throw py::value_error("cross entropy class_weights length mismatch");
        }
    }
    bool has_ignore = false;
    std::int64_t ignore_index = 0;
    if (!ignore_index_obj.is_none()) {
        if (py::isinstance<py::bool_>(ignore_index_obj)) {
            throw py::value_error("ignore_index must be an integer");
        }
        ignore_index = py::cast<std::int64_t>(ignore_index_obj);
        has_ignore = true;
    }
    py::array grad(z.array.dtype(), {static_cast<py::ssize_t>(batch), static_cast<py::ssize_t>(classes)});
    double loss = 0.0;
    {
        py::gil_scoped_release release;
        dispatch(z.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
            const T* wptr = weights.has_value() ? static_cast<const T*>(weights->data()) : nullptr;
            loss = ::neuralpy::cpu::cross_entropy_loss<T>(
                batch, classes, static_cast<const T*>(z.data()), labels.data(),
                label_smoothing, wptr, has_ignore, ignore_index,
                static_cast<T*>(grad.mutable_data()));
        });
    }
    return py::make_tuple(loss, grad);
}

// -------------------------------------------------------------- optimizers
void sgd_step(
    const py::object& data_obj, const py::object& grad_obj, const py::object& buf_obj,
    double lr, double momentum, double dampening, bool nesterov,
    double weight_decay, bool first_step) {
    TypedArray data = require_float(data_obj, "sgd data", -1, true);
    TypedArray grad = require_float(grad_obj, "sgd grad", -1);
    require_same_dtype(data, grad, "sgd");
    require_same_shape(data.array, grad.array, "sgd");
    auto buf = optional_float(buf_obj, "sgd momentum_buffer", -1, true);
    if (buf.has_value()) {
        require_same_dtype(data, *buf, "sgd momentum_buffer");
        require_same_shape(data.array, buf->array, "sgd momentum_buffer");
    }
    if (momentum != 0.0 && !buf.has_value()) {
        throw py::value_error("sgd momentum requires a momentum_buffer");
    }
    const std::size_t n = data.size();
    if (n == 0) {
        return;
    }
    py::gil_scoped_release release;
    dispatch(data.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
        ::neuralpy::cpu::sgd_step<T>(
            n, static_cast<T*>(data.mutable_data()), static_cast<const T*>(grad.data()),
            buf.has_value() ? static_cast<T*>(buf->mutable_data()) : nullptr,
            lr, momentum, dampening, nesterov, weight_decay, first_step);
    });
}

void adam_step(
    const py::object& data_obj, const py::object& grad_obj,
    const py::object& m_obj, const py::object& v_obj, const py::object& vmax_obj,
    double lr, double beta1, double beta2, double eps, std::int64_t step,
    double weight_decay, bool coupled_weight_decay, double decay_factor,
    bool update_max, bool amsgrad) {
    TypedArray data = require_float(data_obj, "adam data", -1, true);
    TypedArray grad = require_float(grad_obj, "adam grad", -1);
    TypedArray m = require_float(m_obj, "adam exp_avg", -1, true);
    TypedArray v = require_float(v_obj, "adam exp_avg_sq", -1, true);
    require_same_dtype(data, grad, "adam");
    require_same_dtype(data, m, "adam exp_avg");
    require_same_dtype(data, v, "adam exp_avg_sq");
    require_same_shape(data.array, grad.array, "adam");
    require_same_shape(data.array, m.array, "adam exp_avg");
    require_same_shape(data.array, v.array, "adam exp_avg_sq");
    auto vmax = optional_float(vmax_obj, "adam max_exp_avg_sq", -1, true);
    if (vmax.has_value()) {
        require_same_dtype(data, *vmax, "adam max_exp_avg_sq");
        require_same_shape(data.array, vmax->array, "adam max_exp_avg_sq");
    }
    if (amsgrad && !vmax.has_value()) {
        throw py::value_error("amsgrad requires max_exp_avg_sq");
    }
    const std::size_t n = data.size();
    if (n == 0) {
        return;
    }
    py::gil_scoped_release release;
    dispatch(data.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
        ::neuralpy::cpu::adam_step<T>(
            n, static_cast<T*>(data.mutable_data()), static_cast<const T*>(grad.data()),
            static_cast<T*>(m.mutable_data()), static_cast<T*>(v.mutable_data()),
            vmax.has_value() ? static_cast<T*>(vmax->mutable_data()) : nullptr,
            lr, beta1, beta2, eps, step, weight_decay, coupled_weight_decay,
            decay_factor, update_max, amsgrad);
    });
}

void rmsprop_step(
    const py::object& data_obj, const py::object& grad_obj,
    const py::object& sq_obj, const py::object& grad_avg_obj,
    const py::object& buf_obj,
    double lr, double alpha, double eps, double momentum,
    bool centered, double weight_decay) {
    TypedArray data = require_float(data_obj, "rmsprop data", -1, true);
    TypedArray grad = require_float(grad_obj, "rmsprop grad", -1);
    TypedArray sq = require_float(sq_obj, "rmsprop square_avg", -1, true);
    require_same_dtype(data, grad, "rmsprop");
    require_same_dtype(data, sq, "rmsprop square_avg");
    require_same_shape(data.array, grad.array, "rmsprop");
    require_same_shape(data.array, sq.array, "rmsprop square_avg");
    auto grad_avg = optional_float(grad_avg_obj, "rmsprop grad_avg", -1, true);
    if (grad_avg.has_value()) {
        require_same_dtype(data, *grad_avg, "rmsprop grad_avg");
        require_same_shape(data.array, grad_avg->array, "rmsprop grad_avg");
    }
    if (centered && !grad_avg.has_value()) {
        throw py::value_error("centered rmsprop requires grad_avg");
    }
    auto buf = optional_float(buf_obj, "rmsprop momentum_buffer", -1, true);
    if (buf.has_value()) {
        require_same_dtype(data, *buf, "rmsprop momentum_buffer");
        require_same_shape(data.array, buf->array, "rmsprop momentum_buffer");
    }
    if (momentum > 0.0 && !buf.has_value()) {
        throw py::value_error("rmsprop momentum requires momentum_buffer");
    }
    const std::size_t n = data.size();
    if (n == 0) {
        return;
    }
    py::gil_scoped_release release;
    dispatch(data.dtype, [&](auto _tag) {
            using T = typename decltype(_tag)::type;
        ::neuralpy::cpu::rmsprop_step<T>(
            n, static_cast<T*>(data.mutable_data()), static_cast<const T*>(grad.data()),
            static_cast<T*>(sq.mutable_data()),
            grad_avg.has_value() ? static_cast<T*>(grad_avg->mutable_data()) : nullptr,
            buf.has_value() ? static_cast<T*>(buf->mutable_data()) : nullptr,
            lr, alpha, eps, momentum, centered, weight_decay);
    });
}

}  // namespace

PYBIND11_MODULE(_neuralpy_cpu, m) {
    m.doc() = "NeuralPy optional native C++17 CPU engine";
    m.def("configure_blas", &configure_blas, py::arg("library_path"));
    m.def("blas_available", &::neuralpy::cpu::blas_available);
    m.def("blas_info", &::neuralpy::cpu::blas_info);
    m.def("blas_symbol", &::neuralpy::cpu::blas_symbol);
    m.def("set_blas_threads", &set_blas_threads, py::arg("threads"));
    m.def("get_blas_threads", &get_blas_threads);
    m.def("set_num_threads", &set_num_threads, py::arg("threads"));
    m.def("get_num_threads", &get_num_threads);
    m.def("info", &info);

    m.def("dense_forward", &dense_forward);
    m.def("dense_backward", &dense_backward);

    m.def("relu_forward", &relu_forward);
    m.def("relu_backward", &relu_backward);
    m.def("leaky_relu_forward", &leaky_relu_forward);
    m.def("leaky_relu_backward", &leaky_relu_backward);
    m.def("sigmoid_forward", &sigmoid_forward);
    m.def("sigmoid_backward", &sigmoid_backward);
    m.def("tanh_forward", &tanh_forward);
    m.def("tanh_backward", &tanh_backward);
    m.def("gelu_forward", &gelu_forward);
    m.def("gelu_backward", &gelu_backward);
    m.def("softmax_forward", &softmax_forward);
    m.def("softmax_backward", &softmax_backward);

    m.def("mse_loss", &mse_loss);
    m.def("mae_loss", &mae_loss);
    m.def("huber_loss", &huber_loss);
    m.def("binary_cross_entropy_loss", &binary_cross_entropy_loss);
    m.def("cross_entropy_loss", &cross_entropy_loss,
          py::arg("logits"), py::arg("labels"), py::arg("label_smoothing") = 0.0,
          py::arg("class_weights") = py::none(), py::arg("ignore_index") = py::none());

    m.def("sgd_step", &sgd_step);
    m.def("adam_step", &adam_step);
    m.def("rmsprop_step", &rmsprop_step);
}
