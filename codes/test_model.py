import argparse
import gzip
from pathlib import Path
from struct import unpack

import numpy as np

import mynn as nn


def read_images(path):
    with gzip.open(path, 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows * cols)
    return images.astype(np.float32) / 255.0


def read_labels(path):
    with gzip.open(path, 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels.astype(np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['mlp', 'cnn'], default='mlp')
    parser.add_argument('--model-path', default='../outputs/models/mlp_sgd/best_model.pickle')
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args()

    code_dir = Path(__file__).resolve().parent
    data_dir = code_dir / 'dataset' / 'MNIST'
    test_imgs = read_images(data_dir / 't10k-images-idx3-ubyte.gz')
    test_labs = read_labels(data_dir / 't10k-labels-idx1-ubyte.gz')

    if args.model == 'mlp':
        model = nn.models.Model_MLP()
    else:
        model = nn.models.Model_CNN()
    model.load_model(args.model_path)

    correct = 0
    for start in range(0, test_imgs.shape[0], args.batch_size):
        logits = model(test_imgs[start:start + args.batch_size])
        preds = np.argmax(logits, axis=1)
        correct += np.sum(preds == test_labs[start:start + args.batch_size])

    print(correct / test_imgs.shape[0])


if __name__ == '__main__':
    main()
