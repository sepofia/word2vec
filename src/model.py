"""
Model Design (Skip-Gram with Negative Sampling)

Embedding matrices:
W_in  [VxD] - center word embeddings, V - vocabulary size, D - embedding dimension
W_out [VxD] - context word embeddings
start initialisation: uniform distribution [-1/2D; 1/2D]
"""


import numpy as np
from random import randint


# HYPERPARAMETERS
D = 128                     # embedding size
max_window_size = 6         # max possible size of the context window
k = 5                       # size of the negative sampling
batch_size = 1
number_epochs = 1
lr_start = 0.025             # start learning rate
lr_min = 1e-4               # min learning rate


def create_model(V: int, train_dataset: list, neg_sample: np.array,
                 W_in: np.array=None, W_out: np.array=None) -> (np.array, np.array, list, np.array, np.array):
    # V - vocabulary size
    # batch_k: (batch_size, window_size)
    if W_in is None or W_out is None:
        W_in = np.random.uniform(-1 / (2 * D), 1 / (2 * D), size=(V, D))
        W_out = np.random.uniform(-1 / (2 * D), 1 / (2 * D), size=(V, D))

    def train_one_batch(batch_c: np.array, batch_o: np.array, batch_n: np.array, lr: float):
        def log_sigmoid(x: np.array):
            return -np.logaddexp(0, -x)
        def sigmoid(x: np.array):
            x = np.clip(x, -30, 30)
            return 1 / (1 + np.exp(-x))

        # take the embeddings
        w_c, w_o, w_n = W_in[batch_c], W_out[batch_o], W_out[batch_n]

        # calculate the scores for sigmoid function
        s_pos = np.vecdot(w_c, w_o)
        w_c_extended = np.broadcast_to(w_c[:, None, :], w_n.shape)
        s_neg = np.vecdot(w_c_extended, w_n)

        # calculate loss
        loss_pos = -log_sigmoid(s_pos)
        loss_neg = -log_sigmoid(-s_neg)
        loss = np.mean(loss_pos + np.sum(loss_neg, axis=1))

        # Gradient: VaVoom!
        # (scale by 1/B since loss is mean over batch)
        B = batch_c.shape[0]
        coef_pos = (sigmoid(s_pos) - 1)[:, np.newaxis] / B
        coef_neg = (sigmoid(s_neg))[:, :, np.newaxis] / B

        grad_v_c = (coef_pos * w_o + np.sum(coef_neg * w_n, axis=1))  # (B, D)
        grad_v_o = (coef_pos * w_c)                                   # (B, D)
        grad_v_n = (coef_neg * w_c[:, np.newaxis, :])                 # (B, k, D)

        # gradient aggregation
        np.add.at(W_in, batch_c, -lr * grad_v_c)
        np.add.at(W_out, batch_o, -lr * grad_v_o)
        for i in range(grad_v_n.shape[1]):
            np.add.at(W_out, batch_n[:, i], -lr * grad_v_n[:, i, :])
        # print(W_in)
        # print(grad_v_c)

        return loss


    def train(train_dataset: list, neg_sample: np.array):
        len_dataset = len(train_dataset)
        min_loss = np.inf
        W_in_best, W_out_best = None, None
        losses = []
        batches_number = number_epochs * ((len_dataset * max_window_size * 2) // batch_size + 1)
        batch_counter = 0

        for epoch in range(number_epochs):
            print(f'Epoch {epoch + 1}/{number_epochs} ---------------------------------------------------------------')
            # create batches
            batch_c, batch_o, batch_n = (np.zeros(shape=(batch_size,), dtype=int),
                                         np.zeros(shape=(batch_size,), dtype=int),
                                         np.zeros(shape=(batch_size, k), dtype=int))
            cur_batch_size = 0
            for i in range(len_dataset):
                window_size = randint(1, max_window_size)
                # iterate over context words
                for j in range(max(i - window_size, 0), min(len_dataset, i + window_size + 1)):
                    if i != j:
                        # print(cur_batch_size)
                        batch_c[cur_batch_size] = train_dataset[i]
                        batch_o[cur_batch_size] = train_dataset[j]
                        # Draw k negatives; ensure none equal the positive context word
                        negs = np.random.choice(neg_sample, size=k)
                        while True:
                            bad = (negs == train_dataset[j])
                            if not np.any(bad):
                                break
                            negs[bad] = np.random.choice(neg_sample, size=bad.sum())
                        batch_n[cur_batch_size, :] = negs
                        cur_batch_size += 1

                        if cur_batch_size == batch_size:                                  # launch training
                            batch_counter += 1
                            lr = lr_start - (lr_start - lr_min) * (batch_counter / batches_number)
                            loss = train_one_batch(batch_c, batch_o, batch_n, lr)
                            if batch_counter % 1000000 == 0:
                                print(f'Batch #{batch_counter}, lr={round(lr, 2)}, loss: {loss}')
                                losses.append(loss)

                                if loss < min_loss:
                                    min_loss = loss
                                    W_in_best, W_out_best = W_in.copy(), W_out.copy()

                            cur_batch_size = 0

        return losses, W_in_best, W_out_best

    losses, W_in_best, W_out_best = train(train_dataset, neg_sample)
    return W_in, W_out, losses, W_in_best, W_out_best
