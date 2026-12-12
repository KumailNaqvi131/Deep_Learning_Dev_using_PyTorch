// Book sections: "Working with libTorch", "Importing a TorchScript Model"
//
// Loads the traced CATFISH model (outputs/catfish_traced.pt from
// 04_torchscript_tracing.py) in C++ and runs a prediction. No Python needed.
//
// Build: see libtorch/README.md

#include <torch/script.h>
#include <iostream>
#include <memory>

int main(int argc, const char* argv[]) {
  if (argc != 2) {
    std::cerr << "usage: catfish-cpp <path-to-catfish_traced.pt>\n";
    return 1;
  }

  torch::jit::script::Module module;
  try {
    module = torch::jit::load(argv[1]);
  } catch (const c10::Error& e) {
    std::cerr << "error loading the model\n";
    return 1;
  }
  module.eval();
  std::cout << "model loaded\n";

  // A random 224x224 RGB "image". In a real app, decode an image with OpenCV
  // and normalise it exactly like the Python transforms.
  std::vector<torch::jit::IValue> inputs;
  inputs.push_back(torch::rand({1, 3, 224, 224}));

  torch::NoGradGuard no_grad;
  at::Tensor output = module.forward(inputs).toTensor();
  at::Tensor probs = torch::softmax(output, 1);

  const char* classes[] = {"cat", "fish"};
  int64_t idx = probs.argmax(1).item<int64_t>();
  std::cout << "probabilities: " << probs << "\n";
  std::cout << "prediction: " << classes[idx] << "\n";
  return 0;
}
