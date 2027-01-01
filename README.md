# Explainable Vietnamese fake-news detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyenddung/Fake-News-Detections-by-PhoBert/blob/main/baseline.ipynb)

A fine-tuned **PhoBERT** classifier that says whether a Vietnamese article looks real or fake, **SHAP** to show which words drove that decision, and **Gemini** to explain it in plain language.

Code and data for *Scalable Explainable System for Detecting Fake News in Media* (Nguyen Duc Dung, Nguyen Thang Long, Cu Nam Khanh, Mai Van Cao), accepted at IEEE AIMS 2026.

## Pipeline

```mermaid
flowchart LR
  A[Article text] --> B[PhoBERT classifier]
  B --> C[Real or fake, with confidence]
  B --> D[SHAP: most influential words]
  A --> E[Gemini: written explanation]
```

## Results

Outputs saved in [`baseline.ipynb`](baseline.ipynb):

| Test set | Articles | Accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|---|
| **Articles from other sources** | 44 | **86.4%** | **0.848** | **0.924** |
| Random split, same sources as training | 63 | 100% | 1.000 | 1.000 |

**Read the first row as the real result.** In the crawled data each label comes from a single outlet, so on the random split the model can score perfectly by recognising an outlet's writing style. Accuracy drops once the articles come from elsewhere, and 44 articles is a small sample.

## Data

| File | Articles | Source | Label |
|---|---|---|---|
| [`vnexpress_True.csv`](vnexpress_True.csv) | 140 | vnexpress.net | `true` |
| [`viet_tan_Fake.csv`](viet_tan_Fake.csv) | 442 | viettan.org | `fake` |

Labels were assigned **by outlet**. Individual articles were not fact-checked, so a label describes the source and is not a verdict on any one article.

The training notebook reads a slightly larger version from Google Sheets: 628 labelled articles (441 fake, 187 true), split 502 / 63 / 63.

## Notebooks

| Notebook | Purpose |
|---|---|
| [`crawl_tin_gia.ipynb`](crawl_tin_gia.ipynb) | Crawl articles with BeautifulSoup and Selenium |
| [`fake_true_eda_notebook.ipynb`](fake_true_eda_notebook.ipynb) | Article lengths and top phrases per label |
| [`baseline.ipynb`](baseline.ipynb) | Train, evaluate, SHAP, Gemini explanation |

## Run it

1. Open `baseline.ipynb` in Colab and choose a GPU runtime.
2. Change `SAVE_DIR` and `MODEL_PATH` to a folder in your own Google Drive.
3. Use your own Gemini API key for the explanation step. Keep it in Colab Secrets, not in the notebook.
4. Run the cells in order.

**Training setup:** `vinai/phobert-base`, 256 tokens, 3 epochs, batch size 8, learning rate 2e-5, weight decay 0.01, mixed precision.

## Limitations

- One outlet per label in training, so style and topic are mixed up with the label.
- Small dataset, and more than twice as many fake articles as true ones.
- SHAP shows what the model relied on, not whether a claim is true.
