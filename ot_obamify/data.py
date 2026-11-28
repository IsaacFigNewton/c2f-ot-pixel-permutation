"""Data loading utilities for MNIST."""
import os
import urllib.request
import numpy as np

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DEFAULT_DATA_DIR = "./data"


def load_mnist_test(data_dir=DEFAULT_DATA_DIR):
    """Return (images uint8 [N,28,28], labels int [N]) from the MNIST test split."""
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "mnist.npz")
    if not os.path.exists(path):
        print("Downloading MNIST ...")
        urllib.request.urlretrieve(MNIST_URL, path)
    with np.load(path) as d:
        return d["x_test"], d["y_test"]
