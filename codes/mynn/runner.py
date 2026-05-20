import numpy as np
import os
from tqdm import tqdm

class RunnerM():
    """
    This is an exmaple to train, evaluate, save, load the model. However, some of the function calling may not be correct 
    due to the different implementation of those models.
    """
    def __init__(self, model, optimizer, metric, loss_fn, batch_size=32, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metric = metric
        self.scheduler = scheduler
        self.batch_size = batch_size

        self.train_scores = []
        self.dev_scores = []
        self.train_loss = []
        self.dev_loss = []
        self.train_iterations = []
        self.dev_iterations = []

    def train(self, train_set, dev_set, **kwargs):

        num_epochs = kwargs.get("num_epochs", 0)
        log_iters = kwargs.get("log_iters", 100)
        eval_interval = kwargs.get("eval_interval", log_iters)
        save_dir = kwargs.get("save_dir", "best_model")

        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)

        best_score = 0
        global_iter = 0

        for epoch in range(num_epochs):
            if hasattr(self.model, 'train'):
                self.model.train()
            X, y = train_set

            assert X.shape[0] == y.shape[0]

            idx = np.random.permutation(range(X.shape[0]))

            X = X[idx]
            y = y[idx]

            num_batches = int(np.ceil(X.shape[0] / self.batch_size))
            for iteration in tqdm(range(num_batches)):
                train_X = X[iteration * self.batch_size : (iteration+1) * self.batch_size]
                train_y = y[iteration * self.batch_size : (iteration+1) * self.batch_size]
                if train_X.shape[0] == 0:
                    continue

                logits = self.model(train_X)
                trn_loss = self.loss_fn(logits, train_y)
                self.train_loss.append(trn_loss)
                
                trn_score = self.metric(logits, train_y)
                self.train_scores.append(trn_score)
                self.train_iterations.append(global_iter)

                # the loss_fn layer will propagate the gradients.
                self.loss_fn.backward()

                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                
                should_eval = (
                    global_iter % eval_interval == 0
                    or iteration == num_batches - 1
                )
                if should_eval:
                    dev_score, dev_loss = self.evaluate(dev_set)
                    self.dev_scores.append(dev_score)
                    self.dev_loss.append(dev_loss)
                    self.dev_iterations.append(global_iter)

                    if dev_score > best_score:
                        save_path = os.path.join(save_dir, 'best_model.pickle')
                        self.save_model(save_path)
                        print(f"best accuracy performence has been updated: {best_score:.5f} --> {dev_score:.5f}")
                        best_score = dev_score

                if (global_iter) % log_iters == 0:
                    dev_info = ""
                    if len(self.dev_scores) > 0:
                        dev_info = f"\n[Dev] loss: {self.dev_loss[-1]}, score: {self.dev_scores[-1]}"
                    print(f"epoch: {epoch}, iteration: {iteration}")
                    print(f"[Train] loss: {trn_loss}, score: {trn_score}")
                    print(dev_info)
                global_iter += 1
        self.best_score = best_score

    def evaluate(self, data_set):
        if hasattr(self.model, 'eval'):
            self.model.eval()
        X, y = data_set
        total_loss = 0.0
        total_score = 0.0
        total_count = 0
        num_batches = int(np.ceil(X.shape[0] / self.batch_size))
        for iteration in range(num_batches):
            batch_X = X[iteration * self.batch_size : (iteration+1) * self.batch_size]
            batch_y = y[iteration * self.batch_size : (iteration+1) * self.batch_size]
            if batch_X.shape[0] == 0:
                continue
            logits = self.model(batch_X)
            batch_loss = self.loss_fn(logits, batch_y)
            batch_score = self.metric(logits, batch_y)
            total_loss += batch_loss * batch_X.shape[0]
            total_score += batch_score * batch_X.shape[0]
            total_count += batch_X.shape[0]
        if hasattr(self.model, 'train'):
            self.model.train()
        return total_score / total_count, total_loss / total_count
    
    def save_model(self, save_path):
        self.model.save_model(save_path)
