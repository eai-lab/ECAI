#include <torch/extension.h>
#include <vector>

torch::Tensor inversion_forward(
  torch::Tensor input,
  torch::Tensor values
);
torch::Tensor inversion_backward(
  torch::Tensor filter,
  torch::Tensor output,
  torch::Tensor input,
  torch::Tensor values,
  torch::Tensor bias
);


#define CHECK_CUDA(x) AT_ASSERTM(x.options().device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) AT_ASSERTM(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x);


torch::Tensor forward(
  torch::Tensor input,
  torch::Tensor values) {
  CHECK_INPUT(input);
  CHECK_INPUT(values);
  return inversion_forward(input, values);
}



torch::Tensor backward(
  torch::Tensor filter,
  torch::Tensor output,
  torch::Tensor input,
  torch::Tensor values,
  torch::Tensor bias) {
  CHECK_INPUT(filter);
  CHECK_INPUT(output);
  CHECK_INPUT(input);
  CHECK_INPUT(values);
  CHECK_INPUT(bias);
  
  return inversion_backward(filter, output, input, values, bias);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward, "Selective processing of certain stored values determined by the specific setup of a given convolution layer. (CUDA)");
  m.def("backward", &backward, "Efficient Gaussian elimination for each convolution layer using filters and outputs, with input data saved from forward pass. (CUDA)");
}
