# Chapter 7: Debugging PyTorch Models

Tools for finding out what's going on inside a model: TensorBoard, hooks, class activation maps, profilers and flame graphs, GPU memory debugging, and gradient checkpointing.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | `SummaryWriter`: scalars, model graph, images, histograms | TensorBoard, Sending Data to TensorBoard | `01_tensorboard_logging.py` |
| 2 | Forward, backward and tensor hooks; activation mean/std per layer | PyTorch Hooks, Plotting Mean and Standard Deviation | `02_pytorch_hooks.py` |
| 3 | CAM heatmaps showing where the model looks | Class Activation Mapping | `03_class_activation_mapping.py` |
| 4 | Slow `BadRandom` transform vs vectorised and GPU versions; cProfile; `torch.profiler`; py-spy | Flame Graphs, Fixing a Slow Transformation | `04_profiling_flame_graphs.py` |
| 5 | nvidia-smi, memory stats, `empty_cache`, catching OOM, max batch size, autocast | Debugging GPU Issues, Checking Your GPU | `05_gpu_debugging.py` |
| 6 | `checkpoint_sequential` on AlexNet, with memory and time compared | Gradient Checkpointing | `06_gradient_checkpointing.py` |

## Run

```bash
cd Chapter_07_Debugging
pip install tensorboard                 # needed for script 01, optional for 02
python 01_tensorboard_logging.py && tensorboard --logdir outputs/runs
python 02_pytorch_hooks.py
python 03_class_activation_mapping.py
python 04_profiling_flame_graphs.py
python 05_gpu_debugging.py
python 06_gradient_checkpointing.py
```

For a real flame graph (`pip install py-spy`):
```bash
py-spy record -o outputs/flame.svg -- python 04_profiling_flame_graphs.py
```
