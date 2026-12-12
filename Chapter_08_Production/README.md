# Chapter 8: PyTorch in Production

This chapter takes the cat/fish model from a training script to a web service, a Docker container and Kubernetes. It then covers TorchScript (tracing and scripting) and running the model from C++.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| | Model definition, transforms, loading from a local path or URL, env var config | Setting Up the Model Parameters, Local Versus Cloud Storage | `catfish_model.py` |
| 1 | Train and save the model to deploy | Model Serving | `01_train_and_save_model.py` |
| 2 | Flask REST API (`/`, `/predict`), logging, Prometheus `/metrics` | Building a Flask Service, Logging and Telemetry | `02_flask_service.py` |
| 3 | Calling the API: in-process test client or real HTTP | | `03_test_client.py` |
| 4 | `torch.jit.trace`, save and load `.pt`, the control-flow pitfall | TorchScript, Tracing | `04_torchscript_tracing.py` |
| 5 | `torch.jit.script`, type annotations, and `torch.export` (modern) | Scripting, TorchScript Limitations | `05_torchscript_scripting.py` |
| 6 | Docker image served with waitress | Building the Docker Container | `Dockerfile` |
| 7 | Kubernetes Deployment and Service, scaling, updates | Deploying on Kubernetes | `k8s/catfish-deployment.yaml` |
| 8 | Loading the traced model in C++ | Working with libTorch | `libtorch/` |

## Run

```bash
cd Chapter_08_Production
pip install flask prometheus_client            # for scripts 02 and 03
python 01_train_and_save_model.py
python 03_test_client.py                       # tests the API in-process, no server needed
python 02_flask_service.py                     # real server on :5000
python 03_test_client.py --url http://localhost:5000   # run this one in a second terminal
python 04_torchscript_tracing.py
python 05_torchscript_scripting.py

# Docker (optional)
docker build -t catfish-service:v1 .
docker run -p 5000:5000 catfish-service:v1
```

You can also query the API with curl:
```bash
curl -F "file=@some_cat.jpg" http://localhost:5000/predict
```

## Changes from the book
- The book uses ResNet-50. This chapter uses ResNet-18 so the Docker image and the model file stay small.
- TorchScript is now in maintenance mode, so `05_torchscript_scripting.py` also shows `torch.export`, its successor.
