from abc import abstractmethod
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
    
    @abstractmethod
    def forward():
        pass

    @abstractmethod
    def backward():
        pass


class Linear(Layer):
    """
    The linear layer for a neural network. You need to implement the forward function and the backward function.
    """
    def __init__(self, in_dim, out_dim, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.W = initialize_method(size=(in_dim, out_dim)) * np.sqrt(2.0 / in_dim)
        self.b = np.zeros((1, out_dim))
        self.grads = {'W' : None, 'b' : None}
        self.input = None # Record the input for backward process.

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda # control the intensity of weight decay
            
    
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input: [batch_size, in_dim]
        out: [batch_size, out_dim]
        """
        self.input = X
        return X @ self.W + self.b

    def backward(self, grad : np.ndarray):
        """
        input: [batch_size, out_dim] the grad passed by the next layer.
        output: [batch_size, in_dim] the grad to be passed to the previous layer.
        This function also calculates the grads for W and b.
        """
        assert self.input is not None
        self.grads['W'] = self.input.T @ grad
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True)
        return grad @ self.W.T
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

class conv2D(Layer):
    """
    The 2D convolutional layer. Try to implement it on your own.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        kh, kw = kernel_size
        scale = np.sqrt(2.0 / (in_channels * kh * kw))
        self.W = initialize_method(size=(out_channels, in_channels, kh, kw)) * scale
        self.b = np.zeros((1, out_channels, 1, 1))
        self.params = {'W': self.W, 'b': self.b}
        self.grads = {'W': None, 'b': None}
        self.input = None
        self.input_padded = None
        self.windows = None
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)
    
    def forward(self, X):
        """
        input X: [batch, channels, H, W]
        W : [1, out, in, k, k]
        no padding
        """
        assert X.ndim == 4
        batch, channels, height, width = X.shape
        kh, kw = self.kernel_size
        assert channels == self.in_channels

        self.input = X
        if self.padding > 0:
            X_pad = np.pad(
                X,
                ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
                mode='constant'
            )
        else:
            X_pad = X
        self.input_padded = X_pad

        windows = sliding_window_view(X_pad, (kh, kw), axis=(2, 3))
        windows = windows[:, :, ::self.stride, ::self.stride, :, :]
        self.windows = windows
        output = np.einsum('nchwxy,ocxy->nohw', windows, self.W, optimize=True)
        output += self.b
        return output

    def backward(self, grads):
        """
        grads : [batch_size, out_channel, new_H, new_W]
        """
        assert self.windows is not None and self.input_padded is not None
        kh, kw = self.kernel_size

        self.grads['W'] = np.einsum('nohw,nchwxy->ocxy', grads, self.windows, optimize=True)
        self.grads['b'] = np.sum(grads, axis=(0, 2, 3), keepdims=True)

        grad_input_pad = np.zeros_like(self.input_padded)
        out_h, out_w = grads.shape[2], grads.shape[3]
        for i in range(kh):
            h_slice = slice(i, i + self.stride * out_h, self.stride)
            for j in range(kw):
                w_slice = slice(j, j + self.stride * out_w, self.stride)
                grad_input_pad[:, :, h_slice, w_slice] += np.einsum(
                    'nohw,oc->nchw',
                    grads,
                    self.W[:, :, i, j],
                    optimize=True
                )

        if self.padding > 0:
            return grad_input_pad[:, :, self.padding:-self.padding, self.padding:-self.padding]
        return grad_input_pad
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}
        
class ReLU(Layer):
    """
    An activation layer.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input = None

        self.optimizable =False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        output = np.where(X<0, 0, X)
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        output = np.where(self.input < 0, 0, grads)
        return output


class Flatten(Layer):
    def __init__(self) -> None:
        super().__init__()
        self.optimizable = False
        self.input_shape = None

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input_shape = X.shape
        return X.reshape(X.shape[0], -1)

    def backward(self, grads):
        return grads.reshape(self.input_shape)


class Dropout(Layer):
    def __init__(self, p=0.5) -> None:
        super().__init__()
        assert 0 <= p < 1
        self.p = p
        self.mask = None
        self.training = True
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        if not self.training or self.p == 0:
            self.mask = None
            return X
        self.mask = (np.random.rand(*X.shape) >= self.p) / (1 - self.p)
        return X * self.mask

    def backward(self, grads):
        if self.mask is None:
            return grads
        return grads * self.mask


class MaxPool2D(Layer):
    def __init__(self, kernel_size=2, stride=2) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        self.kernel_size = kernel_size
        self.stride = stride
        self.input = None
        self.windows = None
        self.max_mask = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        kh, kw = self.kernel_size
        windows = sliding_window_view(X, (kh, kw), axis=(2, 3))
        windows = windows[:, :, ::self.stride, ::self.stride, :, :]
        self.windows = windows
        max_values = np.max(windows, axis=(-2, -1), keepdims=True)
        self.max_mask = (windows == max_values)
        return max_values.squeeze(-1).squeeze(-1)

    def backward(self, grads):
        kh, kw = self.kernel_size
        grad_input = np.zeros_like(self.input)
        mask_count = np.sum(self.max_mask, axis=(-2, -1), keepdims=True)
        grad_windows = self.max_mask * (grads[:, :, :, :, None, None] / mask_count)
        out_h, out_w = grads.shape[2], grads.shape[3]
        for i in range(kh):
            h_slice = slice(i, i + self.stride * out_h, self.stride)
            for j in range(kw):
                w_slice = slice(j, j + self.stride * out_w, self.stride)
                grad_input[:, :, h_slice, w_slice] += grad_windows[:, :, :, :, i, j]
        return grad_input

class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        super().__init__()
        self.model = model
        self.max_classes = max_classes
        self.has_softmax = True
        self.optimizable = False
        self.probs = None
        self.labels = None
        self.grads = None

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)
    
    def forward(self, predicts, labels):
        """
        predicts: [batch_size, D]
        labels : [batch_size, ]
        This function generates the loss.
        """
        labels = labels.astype(np.int64)
        self.labels = labels
        if self.has_softmax:
            self.probs = softmax(predicts)
        else:
            self.probs = predicts
        batch_size = predicts.shape[0]
        eps = 1e-12
        correct_probs = self.probs[np.arange(batch_size), labels]
        return -np.mean(np.log(correct_probs + eps))
    
    def backward(self):
        # first compute the grads from the loss to the input
        batch_size = self.labels.shape[0]
        if self.has_softmax:
            grads = self.probs.copy()
            grads[np.arange(batch_size), self.labels] -= 1
            grads /= batch_size
        else:
            one_hot = np.zeros_like(self.probs)
            one_hot[np.arange(batch_size), self.labels] = 1
            grads = -one_hot / (self.probs + 1e-12) / batch_size
        self.grads = grads
        # Then send the grads to model for back propagation
        if self.model is not None:
            return self.model.backward(self.grads)
        return self.grads

    def cancel_soft_max(self):
        self.has_softmax = False
        return self
    
class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    pass
       
def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition
