"""
Vocabulary creating strategy:
Frequency-based top-K vocabulary with an <UNK> token for rare words.

Negative sampling:
Using Unigram distribution raised to 3/4 power
from "Distributed Representations of Words and Phrases and their Compositionality", T.Mikolov
https://arxiv.org/pdf/1310.4546

Probabilistic positive subsampling of frequent words:
from "Distributed Representations of Words and Phrases and their Compositionality", T.Mikolov
https://arxiv.org/pdf/1310.4546 , p.4
"""

import numpy as np
from math import sqrt
from random import random


# HYPERPARAMETERS
max_vocab_size = 100000      # max vocab size
t = 1e-3                    # for positive subsampling
N = max_vocab_size * 100    # size of the pre-computed sampling table for a negative sampling


def load_text(filepath: str='../data/text8') -> str:
    with open(filepath, 'r') as handle:
        text = handle.read()
    return text


def dataset_preparation(text: str) -> (list, dict, list, dict):
    def calc_word_counts(words_array: list) -> dict:
        word_counts = {}
        for word in words_array:
            word_counts[word] = word_counts.get(word, 0) + 1
        return word_counts

    all_words_from_text = text.split()
    # calculate the count of every word presenting in the text
    words_counts = calc_word_counts(all_words_from_text)
    vocab = set(sorted(words_counts, key=words_counts.get, reverse=True)[:max_vocab_size])  # the most frequent words

    # replace the most unfrequent words with <UNKNOWN> token = '<unk>'
    upd_words_from_text = [word if word in vocab else '<unk>' for word in all_words_from_text]
    upd_words_counts = calc_word_counts(upd_words_from_text)

    unique_words = upd_words_counts.keys()   # final vocabulary
    # V = len(unique_words)                   # size of our vocabulary

    ind2word = list(unique_words)
    word2ind = dict(zip(ind2word, range(len(ind2word))))

    return upd_words_from_text, upd_words_counts, ind2word, word2ind


def negative_sampling(words_counts: dict, ind2word: list) -> np.array:
    # separate the counts into a np.array (index = word_index)
    counts_array = np.array([words_counts[w] for w in ind2word])
    # raise the frequency in the 3/4 power
    raised_counts = np.power(counts_array, 0.75)
    sum_raised_counts = np.sum(raised_counts)
    weights = raised_counts / sum_raised_counts  # probability of occurrence of every word

    # Pre-compute a sampling table.
    # To draw k negatives: pick k random indices in [0, N−1] and read the word indices. Cost: O(1) per draw.
    neg_sample = np.random.choice(a=len(weights), size=N, p=weights)
    return neg_sample


def positive_sampling(words_array: list, words_counts: dict, word2ind: dict) -> list:
    # Subsampling: discard frequent words with a probability P(discard):
    # P(discard) = 1 - sqrt(t / f(w))
    # where t ~ 1e-5 --> chosen threshold

    dataset = []  # updated words_array (with discarding the most frequent words with calculated probability)
    total_count = sum(words_counts.values())

    for word in words_array:
        cur_freq = words_counts[word] / total_count

        p_acc = sqrt(t / cur_freq)  # probability of acceptance
        if random() < p_acc:
            dataset.append(word2ind[word])

    return dataset


def launch_data_preparation(filepath: str='../data/text8') -> (np.array, list, list, dict):
    text = load_text(filepath)
    print('Text successfully loaded')
    words_from_text, words_counts, ind2word, word2ind = dataset_preparation(text)
    print('Words successfully prepared')
    neg_sample = negative_sampling(words_counts, ind2word)
    print('Negative sample successfully created')
    dataset = positive_sampling(words_from_text, words_counts, word2ind)
    print('Positive sample successfully created')

    return neg_sample, dataset, ind2word, word2ind
