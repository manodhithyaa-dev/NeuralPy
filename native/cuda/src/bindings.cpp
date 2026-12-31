#include "neuralpy/cuda/engine.hpp"

#include <cuda_runtime.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <string>

namespace py = pybind11;

namespace {

std::int64_t as_ptr(py::handle h) {
    if (!py::isinstance<py::int_>(h)) {
        throw py::type_error("device pointer must be an integer handle");
    }
    return py::cast<std::int64_t>(h);
}

void upload(py::object ptr_obj, py::array arr) {
    std::int64_t ptr = as_ptr(ptr_obj);
    if ((arr.flags() & py::array::c_style) == 0) {
        throw py::value_error("upload source must be C-contiguous");
    }
    ::neuralpy::cuda::upload(ptr, reinterpret_cast<std::uintptr_t>(arr.data()),
                             static_cast<std::size_t>(arr.nbytes()));
}

void download(py::array arr, py::object ptr_obj) {
    std::int64_t ptr = as_ptr(ptr_obj);
    if (!(arr.flags() & py::array::c_style)) {
        throw py::value_error("download destination must be C-contiguous");
    }
    if (!arr.writeable()) {
        throw py::value_error("download destination must be writeable");
    }
    ::neuralpy::cuda::download(reinterpret_cast<std::uintptr_t>(arr.mutable_data()), ptr,
                               static_cast<std::size_t>(arr.nbytes()));
}

py::dict info() {
    py::dict d;
    d["name"] = "neuralpy-cuda";
    d["version"] = "0.1.0";
    int count = ::neuralpy::cuda::device_count();
    d["device_count"] = count;
    if (count > 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            d["device_name"] = std::string(prop.name);
            d["compute_capability"] = std::to_string(prop.major) + "." + std::to_string(prop.minor);
            d["total_memory"] = static_cast<std::uint64_t>(prop.totalGlobalMem);
        }
    }
    int runtime = 0;
    cudaRuntimeGetVersion(&runtime);
    d["cuda_runtime_version"] = runtime;
    d["dtypes"] = py::make_tuple("float32");
    return d;
}

py::tuple mem_info() {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    ::neuralpy::cuda::mem_info(&free_bytes, &total_bytes);
    return py::make_tuple(free_bytes, total_bytes);
}

}  // namespace

PYBIND11_MODULE(_neuralpy_cuda, m) {
    m.doc() = "NeuralPy optional CUDA execution engine (float32)";
    m.def("info", &info);
    m.def("device_count", &::neuralpy::cuda::device_count);
    m.def("set_device", &::neuralpy::cuda::set_device, py::arg("index"));
    m.def("mem_info", &mem_info);
    m.def("device_synchronize", &::neuralpy::cuda::device_synchronize);
    m.def("malloc_bytes", &::neuralpy::cuda::malloc_bytes, py::arg("nbytes"));
    m.def("free_bytes", &::neuralpy::cuda::free_bytes, py::arg("ptr"));
    m.def("upload", &upload, py::arg("ptr"), py::arg("array"));
    m.def("download", &download, py::arg("array"), py::arg("ptr"));
    m.def("memset_zero", &::neuralpy::cuda::memset_zero, py::arg("ptr"), py::arg("nbytes"));

    m.def("dense_forward", &::neuralpy::cuda::dense_forward,
          py::arg("x"), py::arg("w"), py::arg("b"), py::arg("out"),
          py::arg("m"), py::arg("k"), py::arg("n"), py::arg("has_bias"));
    m.def("dense_backward", &::neuralpy::cuda::dense_backward,
          py::arg("g"), py::arg("x"), py::arg("w"), py::arg("wg"), py::arg("bg"),
          py::arg("dx"), py::arg("m"), py::arg("k"), py::arg("n"),
          py::arg("has_bias"), py::arg("overwrite_wg"));

    m.def("relu_forward", &::neuralpy::cuda::relu_forward);
    m.def("relu_backward", &::neuralpy::cuda::relu_backward);
    m.def("leaky_relu_forward", &::neuralpy::cuda::leaky_relu_forward);
    m.def("leaky_relu_backward", &::neuralpy::cuda::leaky_relu_backward);
    m.def("sigmoid_forward", &::neuralpy::cuda::sigmoid_forward);
    m.def("sigmoid_backward", &::neuralpy::cuda::sigmoid_backward);
    m.def("tanh_forward", &::neuralpy::cuda::tanh_forward);
    m.def("tanh_backward", &::neuralpy::cuda::tanh_backward);
    m.def("gelu_forward", &::neuralpy::cuda::gelu_forward);
    m.def("gelu_backward", &::neuralpy::cuda::gelu_backward);
    m.def("softmax_forward", &::neuralpy::cuda::softmax_forward);
    m.def("softmax_backward", &::neuralpy::cuda::softmax_backward);

    m.def("mse_loss", &::neuralpy::cuda::mse_loss);
    m.def("mae_loss", &::neuralpy::cuda::mae_loss);
    m.def("huber_loss", &::neuralpy::cuda::huber_loss);
    m.def("binary_cross_entropy_loss", &::neuralpy::cuda::binary_cross_entropy_loss);
    m.def("cross_entropy_loss", &::neuralpy::cuda::cross_entropy_loss,
          py::arg("z"), py::arg("labels"), py::arg("g"), py::arg("batch"), py::arg("classes"),
          py::arg("label_smoothing"), py::arg("class_weights"), py::arg("has_weights"),
          py::arg("has_ignore"), py::arg("ignore_index"));

    m.def("sgd_step", &::neuralpy::cuda::sgd_step);
    m.def("adam_step", &::neuralpy::cuda::adam_step);
    m.def("rmsprop_step", &::neuralpy::cuda::rmsprop_step);
}
