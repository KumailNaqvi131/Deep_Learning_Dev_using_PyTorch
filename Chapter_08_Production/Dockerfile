# Book section: "Building the Docker Container"
#
# Build (from this Chapter_08_Production folder, after 01_train_and_save_model.py):
#   docker build -t catfish-service:v1 .
# Run:
#   docker run -p 5000:5000 catfish-service:v1
# Test:
#   python 03_test_client.py --url http://localhost:5000
#
# Load a different model without rebuilding (book: "Local Versus Cloud Storage"):
#   docker run -p 5000:5000 -e CATFISH_MODEL_LOCATION=https://example.com/model.pth catfish-service:v1

FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch wheels are far smaller than the CUDA ones
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir flask waitress prometheus_client pillow

COPY catfish_model.py ./
COPY 02_flask_service.py ./catfish_service.py
COPY outputs/catfish_model.pth ./catfish_model.pth

ENV CATFISH_MODEL_LOCATION=/app/catfish_model.pth
EXPOSE 5000

# waitress = a production WSGI server (Flask's built-in server is for development)
CMD ["waitress-serve", "--host=0.0.0.0", "--port=5000", "catfish_service:app"]
