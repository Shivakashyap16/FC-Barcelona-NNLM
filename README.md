# FC Barcelona Neural Network Language Model (NNLM)

A feed-forward neural network language model implemented **from scratch in NumPy**. It learns to predict the next word from the previous three words using trainable embeddings, a `tanh` hidden layer, a vanilla softmax output layer, manually implemented back-propagation, and mini-batch SGD.

> This is an educational NLP project, not an official FC Barcelona product and not a factual football-news generator.

## Highlights

- Built with NumPy; no deep-learning framework or pretrained embeddings.
- Word-level vocabulary with `<PAD>`, `<UNK>`, `<BOS>`, and `<EOS>` tokens.
- Explicit forward pass, loss calculation, backward pass, gradient checking, and training loop.
- Hyperparameter experiments with model selection by validation perplexity.
- Next-word prediction and temperature-based text generation.

## Selected model and results

| Item | Result |
|---|---:|
| Context window | 3 words |
| Embedding dimension | 50 |
| Hidden units | 64 (`tanh`) |
| Vocabulary size | 1,424 |
| Trainable parameters | 173,424 |
| Best epoch | 6 |
| Test perplexity | **100.24** |
| Unigram baseline perplexity | 234.83 |
| Top-1 / Top-3 / Top-5 accuracy | 21.9% / 36.0% / 42.5% |
| Training time (reported run) | ~43 seconds |

The selected run is **Best-so-far with batch 32** (learning rate 0.05, batch size 32, momentum 0.9). Metrics are from the saved evaluation run; results can vary if the corpus or environment changes.

## Repository structure

```text
FC_Barcelona_NNLM/
├── notebooks/
│   └── FC_Barcelona_NNLM.ipynb
├── data/
│   ├── raw/                 # intentionally not distributed
│   ├── processed/           # intentionally not distributed
│   └── source_log.csv       # source metadata and URLs, not article text
├── models/
│   ├── best_model.npz
│   └── training_config.json
├── results/
│   ├── *.png                # training and experiment plots
│   ├── *.csv                # experiment/evaluation tables
│   ├── test_metrics.json
│   ├── next_word_predictions.csv
│   └── generated_samples.txt
├── report/
│   ├── NNLM_Report.md
│   └── NNLM_Report.pdf
├── requirements.txt
└── README.md
```

## Run the notebook

Recommended: Python 3.10+ in Jupyter Notebook, JupyterLab, or Google Colab.

```bash
git clone <YOUR_REPOSITORY_URL>
cd FC_Barcelona_NNLM
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
jupyter lab
```

Open `notebooks/FC_Barcelona_NNLM.ipynb` and run the cells in order. The data-collection cells access public websites, so network access is required to rebuild the corpus. Review each source site's terms and `robots.txt`, use reasonable request delays, and comply with applicable copyright/licensing requirements.

The trained parameters are provided in `models/best_model.npz`; the associated hyperparameters and evaluation metrics are in `models/training_config.json` and `results/test_metrics.json`.

## Dataset and attribution note

The experiment used public FC Barcelona website pages and selected Wikipedia reference material. The repository includes `data/source_log.csv` for provenance (titles, URLs, dates, and word counts), but **does not redistribute the scraped article text or the processed corpus**. Those files are excluded because public availability does not automatically grant permission to republish copyrighted article text. Rebuild the corpus from the original sources only in accordance with their terms. Wikipedia content is subject to its applicable CC BY-SA terms; attribute and share adaptations as required.

## Limitations

- The corpus is small and domain-specific; the model can overfit.
- Word-level tokenisation means rare names may become `<UNK>`.
- A three-word context window cannot maintain long-range meaning or factual consistency.
- Generated samples may be grammatically weak or factually incorrect. Do not treat generated text as verified club news.
- Perplexity is meaningful only relative to a comparable dataset, vocabulary, and preprocessing setup.

See [`report/NNLM_Report.pdf`](report/NNLM_Report.pdf) for the full report and [`report/NNLM_Report.md`](report/NNLM_Report.md) for its Markdown version.

## References

- Bengio et al. (2003), *A Neural Probabilistic Language Model*, Journal of Machine Learning Research.
- Rumelhart, Hinton & Williams (1986), *Learning representations by back-propagating errors*.
- Glorot & Bengio (2010), *Understanding the difficulty of training deep feedforward neural networks*.
- Pascanu et al. (2013), *On the difficulty of training recurrent neural networks*.
- Sennrich et al. (2016), *Neural Machine Translation of Rare Words with Subword Units*.
- Vaswani et al. (2017), *Attention Is All You Need*.
