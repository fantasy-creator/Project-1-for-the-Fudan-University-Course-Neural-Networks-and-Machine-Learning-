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
    parser.add_argument('--optimizer', choices=['sgd', 'momentum'], default='sgd')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.08)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--train-limit', type=int, default=12000)
    parser.add_argument('--valid-limit', type=int, default=2000)
    parser.add_argument('--save-dir', default='../outputs/manual_train')
    args = parser.parse_args()

    np.random.seed(309)
    code_dir = Path(__file__).resolve().parent
    data_dir = code_dir / 'dataset' / 'MNIST'

    train_imgs = read_images(data_dir / 'train-images-idx3-ubyte.gz')
    train_labs = read_labels(data_dir / 'train-labels-idx1-ubyte.gz')

    idx = np.random.permutation(np.arange(train_imgs.shape[0]))
    train_imgs = train_imgs[idx]
    train_labs = train_labs[idx]
    valid_imgs = train_imgs[:args.valid_limit]
    valid_labs = train_labs[:args.valid_limit]
    train_imgs = train_imgs[args.valid_limit:args.valid_limit + args.train_limit]
    train_labs = train_labs[args.valid_limit:args.valid_limit + args.train_limit]

    if args.model == 'mlp':
        model = nn.models.Model_MLP([784, 256, 128, 10], 'ReLU', [1e-4, 1e-4, 1e-4])
    else:
        model = nn.models.Model_CNN(weight_decay=1e-4)

    if args.optimizer == 'sgd':
        optimizer = nn.optimizer.SGD(init_lr=args.lr, model=model)
    else:
        optimizer = nn.optimizer.MomentGD(init_lr=args.lr, model=model, mu=args.momentum)

    loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=10)
    runner = nn.runner.RunnerM(
        model,
        optimizer,
        nn.metric.accuracy,
        loss_fn,
        batch_size=args.batch_size
    )
    runner.train(
        [train_imgs, train_labs],
        [valid_imgs, valid_labs],
        num_epochs=args.epochs,
        log_iters=50,
        eval_interval=50,
        save_dir=args.save_dir
    )
    print(f'Best validation accuracy: {runner.best_score:.4f}')


if __name__ == '__main__':
    main()
