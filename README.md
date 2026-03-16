# Word2Vec (Skip-Gram with Negative Sampling)

Word2Vec implementation: Skip-Gram with negative sampling, trained on text8.
Uses frequency-based vocabulary, positive subsampling, and dynamic context window.

## Project files

| File | Description |
|------|-------------|
| **overview.ipynb** | Notebook: model/data description, examples (most_similar, king-man+woman). |
| **src/data.py** | Data pipeline. |
| **src/model.py** | Model implementation. |
| **src/train.py** | Orchestration of model training. |

## Data and model (releases)

- **Dataset:** [text8](https://github.com/sepofia/word2vec/releases/download/release/text8)

- **Trained model (used in overview):** [model_final.npz](https://github.com/sepofia/word2vec/releases/download/release-model/model_final.npz)

## Quick start

1. Download text8 (link above) and place it (e.g. `data/text8` or adjust path in `data.py`).
2. From project root or `src/`: run training via a script that calls `train.launch_train("model_name")`.
3. Open `overview.ipynb` to load the model and run similarity / analogy examples.
