from abc import abstractmethod
import numpy as np


class Optimizer:
    def __init__(self, init_lr, model) -> None:
        self.init_lr = init_lr
        self.model = model

    @abstractmethod
    def step(self):
        pass


class SGD(Optimizer):
    def __init__(self, init_lr, model):
        super().__init__(init_lr, model)
    
    def step(self):
        for layer in self.model.layers:
            if layer.optimizable == True:
                for key in layer.params.keys():
                    grad = layer.grads[key]
                    if grad is None:
                        continue
                    if layer.weight_decay and key == 'W':
                        grad = grad + layer.weight_decay_lambda * layer.params[key]
                    layer.params[key] -= self.init_lr * grad


class MomentGD(Optimizer):
    def __init__(self, init_lr, model, mu):
        super().__init__(init_lr, model)
        self.mu = mu
        self.velocity = {}
    
    def step(self):
        for layer_id, layer in enumerate(self.model.layers):
            if layer.optimizable == True:
                for key in layer.params.keys():
                    grad = layer.grads[key]
                    if grad is None:
                        continue
                    if layer.weight_decay and key == 'W':
                        grad = grad + layer.weight_decay_lambda * layer.params[key]
                    state_key = (layer_id, key)
                    if state_key not in self.velocity:
                        self.velocity[state_key] = np.zeros_like(layer.params[key])
                    self.velocity[state_key] = self.mu * self.velocity[state_key] - self.init_lr * grad
                    layer.params[key] += self.velocity[state_key]
