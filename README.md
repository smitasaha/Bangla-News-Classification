# A Feature-Level Multi-Transformer Ensemble for Multi-Class Bangla News Classification

Fine-tunes BanglaBERT, mBERT and XLM-RoBERTa for nine-class Bangla news classification, then
fuses their frozen mean-pooled features (3 x 768 = 2,304-d) with an L2-regularized logistic regression.

## Results (clean test set, 16,792 articles)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Feature-level fusion | 0.9638 | 0.9540 |
| BanglaBERT | 0.9586 | 0.9490 |
| XLM-RoBERTa | 0.9434 | 0.9287 |
| mBERT | 0.9184 | 0.9038 |

## Trained model
Hugging Face: [bangla-news-classification-model](https://huggingface.co/Mosharof6050/bangla-news-classification-model)

## Setup
Python 3.11, PyTorch 2.9.1, Transformers 5.22.2.

    pip install -r requirements.txt
    pip install git+https://github.com/csebuetnlp/normalizer

A CUDA build of PyTorch should be installed from pytorch.org.

## Data
The dataset is not included. See `data/README.md`.

## Code layout
- `configs/config.py`: paths, labels and hyperparameters
- `src/`: data preparation, fine-tuning, feature extraction, fusion and evaluation scripts
- `results/performance_metrics/`, `results/figures/`: result tables and figures

Run scripts from the project root, for example `python src/train.py --model banglabert`.

## Licenses
Code license: [to be decided]. The models and the dataset follow their own licenses: [to be filled in].
