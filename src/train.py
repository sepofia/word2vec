from data import launch_data_preparation
from model import create_model
import numpy as np


def launch_train(model_name: str):
    neg_sample, dataset, ind2word, word2ind = launch_data_preparation()
    vocab_size = len(ind2word)
    print(f'The size of the dataset is: {len(dataset)}')

    # w_matrices = np.load('models/model2_best_b1_1e.npz')
    # W_in_init, W_out_init = w_matrices['W_in'], w_matrices['W_out']

    print('Start training')
    W_in, W_out, losses, W_in_best, W_out_best = create_model(vocab_size, dataset, neg_sample)

    np.savez(f"models/{model_name}.npz", W_in=W_in, W_out=W_out, ind2word=ind2word)
    np.savez(f"models/{model_name}_best.npz", W_in=W_in_best, W_out=W_out_best, ind2word=ind2word)
    print(f'The model {model_name} has been trained successfully and saved to the file')
