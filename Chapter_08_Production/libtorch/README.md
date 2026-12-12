# Running the model from C++ with libTorch

These steps correspond to the book sections "Obtaining libTorch and Hello World" and "Importing a TorchScript Model".

1. Create the traced model:
   ```bash
   cd ..                      # Chapter_08_Production
   python 01_train_and_save_model.py
   python 04_torchscript_tracing.py   # writes outputs/catfish_traced.pt
   ```
2. Get libTorch. Either download the C++ zip from https://pytorch.org/get-started/locally/ (choose "LibTorch"), or reuse the copy that ships inside your Python install:
   ```bash
   python -c "import torch; print(torch.utils.cmake_prefix_path)"
   ```
3. Build:
   ```bash
   cd libtorch
   mkdir build && cd build
   cmake -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')" ..
   cmake --build . --config Release
   ```
4. Run:
   ```bash
   ./catfish-cpp ../../outputs/catfish_traced.pt
   ```
