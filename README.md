# Fake News Classifier

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white) ![NLP](https://img.shields.io/badge/NLP-Text%20Classification-blue)

An end-to-end Machine Learning and Natural Language Processing (NLP) project that explores linguistic patterns in news articles and benchmarks classical text classification models using the ISOT Fake News Dataset of 44,898 articles.

The project focuses on reproducible experimentation, leakage-safe feature extraction, model comparison and evaluation on unseen data.

## Features

- Dataset cleaning, exact article-body deduplication and conflicting-label removal.
- Exploratory data analysis, tokenization, stop-word removal and lemmatization.
- Part-of-speech (POS) tagging and named entity recognition (NER) using spaCy.
- Unigram and bigram analysis, VADER sentiment analysis, and LDA/LSA topic modelling.
- Bag of Words and TF-IDF feature extraction with unigram and bigram features.
- Logistic Regression and linear SVM trained using stochastic gradient descent (SGD).
- Scikit-learn pipelines, stratified cross-validation and held-out test evaluation.
- Model persistence using Joblib for reusable inference.

## Tech Stack

| Category | Technologies |
| --- | --- |
| Language | Python |
| Data processing | Pandas |
| NLP | NLTK, spaCy, VADER |
| Topic modelling | Gensim |
| Machine learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Model persistence | Joblib |
| Development | Jupyter Notebook |

## Dataset

The [ISOT Fake News Dataset](https://www.uvic.ca/engineering/ece/isot/datasets/) was developed by the Information Security and Object Technology research lab at the University of Victoria, Canada.

| File | Class | Original articles |
| --- | --- | ---: |
| `Fake.csv` | Fake News | 23,481 |
| `True.csv` | Factual News | 21,417 |
| **Total** | | **44,898** |

The dataset includes article titles, bodies, subjects and publication dates. The classifier uses the combined headline and article body. The number of usable articles is determined after cleaning.

Download the CSV files from the [Kaggle dataset mirror](https://www.kaggle.com/datasets/emineyetm/fake-news-detection-datasets) and place them in the `ISOT/` directory.

## Project Workflow

```mermaid
flowchart TD
    A[ISOT dataset] --> B[Cleaning and deduplication]
    B --> C[Stratified 80:20 split]
    C --> D[Training data]
    C --> E[Held-out test data]
    D --> F[Exploratory NLP on training sample]
    D --> G[Vectorizer and classifier pipelines]
    G --> H[Stratified 5-fold cross-validation]
    H --> I[Select model by macro F1]
    I --> J[Refit on full training set]
    J --> K[Final evaluation]
    E --> K
    J --> L[Save trained pipeline]
```

## Models Benchmarked

| Model | Feature extraction | Classifier |
| --- | --- | --- |
| 1 | Bag of Words | Logistic Regression |
| 2 | Bag of Words | Linear SVM (SGD) |
| 3 | TF-IDF | Logistic Regression |
| 4 | TF-IDF | Linear SVM (SGD) |

Each model uses an independent scikit-learn `Pipeline`, ensuring vocabulary and IDF statistics are learned exclusively from the corresponding training partition. Sparse feature matrices are retained throughout training.

Advanced NLP techniques such as NER, sentiment analysis, lemmatization and topic modelling are used for exploration, not as inputs to the supervised classifiers.

## Evaluation

- Stratified 80:20 train-test split with a fixed random seed.
- Stratified 5-fold cross-validation on the training partition.
- Model selection based on mean macro F1-score.
- Accuracy, macro precision, macro recall, macro F1-score and fold-level variability.
- Mean training and validation scoring times.
- Final classification report and confusion matrix on the held-out test set.

### Benchmark Results

Results are generated when the notebook is executed and exported to `isot_model_benchmark.csv`. No unverified performance metrics are reported here.

## Getting Started

### 1. Set up the project

```text
fake-news-classifier/
├── README.md
├── FakeNewsClassifier_ISOT.ipynb
└── ISOT/
    ├── Fake.csv
    └── True.csv
```

### 2. Install dependencies

Python 3.11 is a suggested starting environment; dependency versions have not been pinned or independently tested.

```bash
python -m venv .venv
source .venv/bin/activate  # macOS / Linux
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install pandas seaborn matplotlib spacy nltk vaderSentiment gensim scikit-learn joblib notebook
python -m spacy download en_core_web_sm
```

The notebook downloads the required NLTK stopwords and WordNet resources during setup.

### 3. Run the notebook

From the project root:

```bash
jupyter notebook FakeNewsClassifier_ISOT.ipynb
```

Select **Run All** to execute the complete workflow. Training and topic modelling may take several minutes or longer depending on available hardware.

### Configuration

| Parameter | Default | Description |
| --- | ---: | --- |
| `SEED` | 42 | Reproducible random seed |
| `TEST_SIZE` | 0.20 | Held-out test fraction |
| `EDA_PER_CLASS` | 300 | Maximum exploratory articles per class |
| `MAX_FEATURES` | 100,000 | Maximum vectorizer vocabulary size |

Exploratory NLP uses a bounded training sample to reduce computational cost. Supervised models use the entire cleaned training partition.

## Generated Artifacts

| File | Description |
| --- | --- |
| `isot_model_benchmark.csv` | Cross-validation results for all four models |
| `isot_fake_news_classifier.joblib` | Fitted vectorizer and selected classifier |

## Making Predictions

After running the notebook, load the saved pipeline to classify new article text:

```python
import joblib

model = joblib.load("isot_fake_news_classifier.joblib")

article = "Government announces a new economic policy."
prediction = model.predict([article])[0]

print(prediction)
```

For consistent inference, apply the same headline/body formatting and dateline normalization used during training. Only load Joblib files from trusted sources.

## Limitations

- ISOT factual articles primarily originate from Reuters, which may introduce publisher-specific bias. Removing leading Reuters datelines reduces but does not eliminate this issue.
- Exact deduplication does not eliminate near-duplicate articles or temporal and publisher-related leakage.
- Benchmark performance does not establish real-world factual accuracy. The model learns textual patterns rather than independently verifying claims.

## Future Improvements

- Evaluate on independent datasets with overlap checks.
- Introduce publisher-aware and chronological evaluation splits.
- Benchmark Naive Bayes and transformer-based models such as DistilBERT.
- Add model explainability and deploy inference through FastAPI or Streamlit.

## Acknowledgements

- University of Victoria ISOT Research Lab for the dataset.
- The open-source Python, scikit-learn, NLTK, spaCy and Gensim communities.

This project is intended for educational and experimental purposes, not automated fact-checking.
