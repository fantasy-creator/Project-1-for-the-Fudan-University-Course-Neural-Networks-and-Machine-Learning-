import argparse
import gzip
import json
import pickle
from pathlib import Path
from struct import unpack

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import mynn as nn
from draw_tools.plot import plot


ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR / 'dataset' / 'MNIST'
OUT_DIR = ROOT / 'outputs'
FIG_DIR = OUT_DIR / 'figures'
MODEL_DIR = OUT_DIR / 'models'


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


def load_mnist(valid_size=10000, train_limit=None, valid_limit=None, seed=309):
    train_imgs = read_images(DATA_DIR / 'train-images-idx3-ubyte.gz')
    train_labs = read_labels(DATA_DIR / 'train-labels-idx1-ubyte.gz')
    test_imgs = read_images(DATA_DIR / 't10k-images-idx3-ubyte.gz')
    test_labs = read_labels(DATA_DIR / 't10k-labels-idx1-ubyte.gz')

    rng = np.random.default_rng(seed)
    idx = rng.permutation(np.arange(train_imgs.shape[0]))
    with open(OUT_DIR / 'split_index.pickle', 'wb') as f:
        pickle.dump(idx, f)

    train_imgs = train_imgs[idx]
    train_labs = train_labs[idx]
    valid_imgs = train_imgs[:valid_size]
    valid_labs = train_labs[:valid_size]
    train_imgs = train_imgs[valid_size:]
    train_labs = train_labs[valid_size:]

    if train_limit is not None:
        train_imgs = train_imgs[:train_limit]
        train_labs = train_labs[:train_limit]
    if valid_limit is not None:
        valid_imgs = valid_imgs[:valid_limit]
        valid_labs = valid_labs[:valid_limit]

    return (train_imgs, train_labs), (valid_imgs, valid_labs), (test_imgs, test_labs)


def build_model(model_name, weight_decay):
    if model_name == 'mlp':
        return nn.models.Model_MLP(
            [784, 256, 128, 10],
            'ReLU',
            [weight_decay, weight_decay, weight_decay] if weight_decay > 0 else None
        )
    if model_name == 'cnn':
        return nn.models.Model_CNN(weight_decay=weight_decay)
    raise ValueError(f'Unknown model name: {model_name}')


def build_optimizer(optimizer_name, lr, model, momentum):
    if optimizer_name == 'sgd':
        return nn.optimizer.SGD(init_lr=lr, model=model)
    if optimizer_name == 'momentum':
        return nn.optimizer.MomentGD(init_lr=lr, model=model, mu=momentum)
    raise ValueError(f'Unknown optimizer: {optimizer_name}')


def train_one(name, model_name, optimizer_name, train_set, valid_set, args):
    model = build_model(model_name, args.weight_decay)
    optimizer = build_optimizer(optimizer_name, args.lr, model, args.momentum)
    loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=10)
    runner = nn.runner.RunnerM(
        model,
        optimizer,
        nn.metric.accuracy,
        loss_fn,
        batch_size=args.batch_size
    )

    save_dir = MODEL_DIR / name
    save_dir.mkdir(parents=True, exist_ok=True)
    runner.train(
        train_set,
        valid_set,
        num_epochs=args.epochs_cnn if model_name == 'cnn' else args.epochs_mlp,
        log_iters=args.log_iters,
        eval_interval=args.eval_interval,
        save_dir=str(save_dir)
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.set_tight_layout(True)
    plot(runner, axes)
    axes[0].set_title(f'{name} loss')
    axes[1].set_title(f'{name} accuracy')
    curve_path = FIG_DIR / f'{name}_learning_curve.png'
    fig.savefig(curve_path, dpi=180)
    plt.close(fig)

    return runner, save_dir / 'best_model.pickle', curve_path


def evaluate(model, loss_fn, X, y, batch_size=256):
    if hasattr(model, 'eval'):
        model.eval()
    total_loss = 0.0
    correct = 0
    preds = []
    for start in range(0, X.shape[0], batch_size):
        batch_X = X[start:start + batch_size]
        batch_y = y[start:start + batch_size]
        logits = model(batch_X)
        total_loss += loss_fn(logits, batch_y) * batch_X.shape[0]
        pred = np.argmax(logits, axis=1)
        preds.append(pred)
        correct += np.sum(pred == batch_y)
    preds = np.concatenate(preds)
    return {
        'loss': float(total_loss / X.shape[0]),
        'accuracy': float(correct / X.shape[0]),
        'predictions': preds
    }


def load_model(model_name, model_path):
    model = build_model(model_name, 0.0)
    model.load_model(str(model_path))
    return model


def confusion_matrix(labels, preds, num_classes=10):
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for true, pred in zip(labels, preds):
        matrix[int(true), int(pred)] += 1
    return matrix


def add_gaussian_noise(X, sigma):
    noisy = X + np.random.normal(0.0, sigma, size=X.shape)
    return np.clip(noisy, 0.0, 1.0)


def translate_images(X, shift_y=1, shift_x=1):
    imgs = X.reshape(-1, 28, 28)
    shifted = np.zeros_like(imgs)
    src_y0 = max(0, -shift_y)
    src_y1 = min(28, 28 - shift_y)
    dst_y0 = max(0, shift_y)
    dst_y1 = min(28, 28 + shift_y)
    src_x0 = max(0, -shift_x)
    src_x1 = min(28, 28 - shift_x)
    dst_x0 = max(0, shift_x)
    dst_x1 = min(28, 28 + shift_x)
    shifted[:, dst_y0:dst_y1, dst_x0:dst_x1] = imgs[:, src_y0:src_y1, src_x0:src_x1]
    return shifted.reshape(-1, 784)


def plot_confusion(matrix, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap='Blues')
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    ax.set_xticks(np.arange(10))
    ax.set_yticks(np.arange(10))
    for i in range(10):
        for j in range(10):
            color = 'white' if matrix[i, j] > matrix.max() * 0.55 else 'black'
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center', fontsize=7, color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_misclassified(X, labels, preds, path, max_items=16):
    wrong = np.where(labels != preds)[0][:max_items]
    fig, axes = plt.subplots(4, 4, figsize=(6, 6))
    for ax, idx in zip(axes.reshape(-1), wrong):
        ax.imshow(X[idx].reshape(28, 28), cmap='gray')
        ax.set_title(f'true {labels[idx]} / pred {preds[idx]}', fontsize=8)
        ax.axis('off')
    for ax in axes.reshape(-1)[len(wrong):]:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_first_conv(model, path):
    conv = model.layers[0]
    weights = conv.params['W']
    filters = weights[:, 0, :, :]
    fig, axes = plt.subplots(2, 4, figsize=(6, 3))
    for ax, filt in zip(axes.reshape(-1), filters):
        vmax = np.max(np.abs(filt))
        ax.imshow(filt, cmap='coolwarm', vmin=-vmax, vmax=vmax)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-limit', type=int, default=12000)
    parser.add_argument('--valid-limit', type=int, default=2000)
    parser.add_argument('--epochs-mlp', type=int, default=8)
    parser.add_argument('--epochs-cnn', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.08)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--log-iters', type=int, default=50)
    parser.add_argument('--eval-interval', type=int, default=50)
    parser.add_argument('--seed', type=int, default=309)
    args = parser.parse_args()

    np.random.seed(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_set, valid_set, test_set = load_mnist(
        train_limit=args.train_limit,
        valid_limit=args.valid_limit,
        seed=args.seed
    )

    experiments = [
        ('mlp_sgd', 'mlp', 'sgd'),
        ('cnn_sgd', 'cnn', 'sgd'),
        ('mlp_momentum', 'mlp', 'momentum'),
    ]

    results = {
        'config': vars(args),
        'data': {
            'train_size': int(train_set[0].shape[0]),
            'valid_size': int(valid_set[0].shape[0]),
            'test_size': int(test_set[0].shape[0])
        },
        'experiments': {}
    }

    model_paths = {}
    for name, model_name, optimizer_name in experiments:
        print(f'\n=== Training {name} ===')
        runner, model_path, curve_path = train_one(name, model_name, optimizer_name, train_set, valid_set, args)
        model_paths[name] = (model_name, model_path)
        best_model = load_model(model_name, model_path)
        loss_fn = nn.op.MultiCrossEntropyLoss(model=best_model, max_classes=10)
        valid_eval = evaluate(best_model, loss_fn, valid_set[0], valid_set[1], args.batch_size)
        test_eval = evaluate(best_model, loss_fn, test_set[0], test_set[1], args.batch_size)
        results['experiments'][name] = {
            'model': model_name,
            'optimizer': optimizer_name,
            'best_valid_accuracy': float(runner.best_score),
            'valid_accuracy': valid_eval['accuracy'],
            'valid_loss': valid_eval['loss'],
            'test_accuracy': test_eval['accuracy'],
            'test_loss': test_eval['loss'],
            'curve': str(curve_path),
            'model_path': str(model_path)
        }

    cnn_model = load_model(*model_paths['cnn_sgd'])
    cnn_loss = nn.op.MultiCrossEntropyLoss(model=cnn_model, max_classes=10)
    clean_eval = evaluate(cnn_model, cnn_loss, test_set[0], test_set[1], args.batch_size)
    noise_eval = evaluate(cnn_model, cnn_loss, add_gaussian_noise(test_set[0], 0.20), test_set[1], args.batch_size)
    shift_eval = evaluate(cnn_model, cnn_loss, translate_images(test_set[0], 2, 2), test_set[1], args.batch_size)

    cm = confusion_matrix(test_set[1], clean_eval['predictions'])
    cm_path = FIG_DIR / 'cnn_confusion_matrix.png'
    plot_confusion(cm, cm_path)
    mis_path = FIG_DIR / 'cnn_misclassified_examples.png'
    plot_misclassified(test_set[0], test_set[1], clean_eval['predictions'], mis_path)
    kernel_path = FIG_DIR / 'cnn_first_layer_kernels.png'
    plot_first_conv(cnn_model, kernel_path)

    results['robustness'] = {
        'cnn_clean_accuracy': clean_eval['accuracy'],
        'cnn_gaussian_noise_sigma_0_20_accuracy': noise_eval['accuracy'],
        'cnn_translation_2px_down_right_accuracy': shift_eval['accuracy']
    }
    results['visualizations'] = {
        'confusion_matrix': str(cm_path),
        'misclassified_examples': str(mis_path),
        'first_conv_kernels': str(kernel_path)
    }
    results['confusion_matrix'] = cm.tolist()

    result_path = OUT_DIR / 'results.json'
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved results to {result_path}')


if __name__ == '__main__':
    main()
