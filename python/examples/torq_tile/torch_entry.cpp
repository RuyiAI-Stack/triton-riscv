// SPDX-License-Identifier: Apache-2.0
// Python binding for an AOT GEMM. Tensor allocation and all data movement are
// inside the invocation, exactly as for torch.mm.
#include <ATen/ops/empty.h>
#include <Python.h>
#include <dlfcn.h>
#include <memory>
#include <torch/csrc/autograd/python_variable.h>

namespace {
using Run = void (*)(const uint64_t *);
struct Gemm {
  void *library;
  Run run;
  long m, k, n, grid;
  bool transposed;
  at::ScalarType dtype;
  ~Gemm() {
    if (library)
      dlclose(library);
  }
};
constexpr auto tag = "triton.rvv.aot_gemm";
void release(PyObject *cap) {
  delete static_cast<Gemm *>(PyCapsule_GetPointer(cap, tag));
}
PyObject *launch(PyObject *self, PyObject *const *args, Py_ssize_t count) {
  auto *op = static_cast<Gemm *>(PyCapsule_GetPointer(self, tag));
  if (!op)
    return nullptr;
  if (count != 2 || !THPVariable_Check(args[0]) ||
      !THPVariable_Check(args[1])) {
    PyErr_SetString(PyExc_TypeError, "expected two torch tensors");
    return nullptr;
  }
  try {
    const auto &a = THPVariable_Unpack(args[0]),
               &b = THPVariable_Unpack(args[1]);
    if (!a.device().is_cpu() || !b.device().is_cpu() || a.dim() != 2 ||
        b.dim() != 2 || a.size(0) != op->m || a.size(1) != op->k ||
        b.size(0) != op->k || b.size(1) != op->n ||
        a.scalar_type() != op->dtype || b.scalar_type() != op->dtype ||
        !a.is_contiguous() ||
        !(op->transposed ? (b.stride(0) == 1 && b.stride(1) == op->k)
                         : b.is_contiguous())) {
      PyErr_SetString(
          PyExc_ValueError,
          "input shape, layout or dtype does not match the compiled GEMM");
      return nullptr;
    }
    auto c = at::empty({op->m, op->n}, a.options());
    uint64_t words[] = {reinterpret_cast<uintptr_t>(a.const_data_ptr()),
                        static_cast<uint64_t>(a.numel()),
                        reinterpret_cast<uintptr_t>(b.const_data_ptr()),
                        static_cast<uint64_t>(b.numel()),
                        reinterpret_cast<uintptr_t>(c.mutable_data_ptr()),
                        static_cast<uint64_t>(c.numel()),
                        static_cast<uint64_t>(op->grid),
                        1,
                        1};
    {
      pybind11::gil_scoped_release unlock;
      op->run(words);
    }
    return THPVariable_Wrap(std::move(c));
  } catch (const std::exception &e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}
PyMethodDef mm = {"mm", reinterpret_cast<PyCFunction>(launch), METH_FASTCALL,
                  nullptr};
PyObject *bind(PyObject *, PyObject *args) {
  const char *path;
  long m, k, n, grid;
  int half, nt;
  if (!PyArg_ParseTuple(args, "slllppl", &path, &m, &k, &n, &half, &nt, &grid))
    return nullptr;
  auto op = std::make_unique<Gemm>();
  op->library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!op->library) {
    PyErr_SetString(PyExc_OSError, dlerror());
    return nullptr;
  }
  op->run = reinterpret_cast<Run>(dlsym(op->library, "rvv_invoke"));
  if (!op->run) {
    PyErr_SetString(PyExc_OSError, dlerror());
    return nullptr;
  }
  auto *arity =
      static_cast<const uint64_t *>(dlsym(op->library, "rvv_arg_words"));
  if (!arity || *arity != 9 || m <= 0 || k <= 0 || n <= 0 || grid <= 0 ||
      grid > INT32_MAX) {
    PyErr_SetString(PyExc_ValueError, "invalid RVV GEMM module or extents");
    return nullptr;
  }
  op->transposed = nt;
  op->m = m;
  op->grid = grid;
  op->k = k;
  op->n = n;
  op->dtype = half ? at::kHalf : at::kFloat;
  auto *cap = PyCapsule_New(op.get(), tag, release);
  if (!cap)
    return nullptr;
  op.release();
  auto *fn = PyCFunction_New(&mm, cap);
  Py_DECREF(cap);
  return fn;
}
PyMethodDef methods[] = {{"bind", bind, METH_VARARGS, nullptr},
                         {nullptr, nullptr, 0, nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "rvv_aot", nullptr, -1, methods};
} // namespace
PyMODINIT_FUNC PyInit_rvv_aot() { return PyModule_Create(&module); }
