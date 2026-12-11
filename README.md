# Drug Review Sentiment Classification using LSTM

A deep-learning project that classifies written drug reviews into **negative**, **neutral**, or **positive** sentiment categories based on the rating associated with each review.

> **Project scope:** This model predicts a sentiment category from review text. It does not predict an exact 1–10 rating and is not a medical decision-support system.

## Project overview

Online drug reviews contain users' experiences and opinions about medications. This project explores whether review text can be used to predict the sentiment category represented by the review's numerical rating.

The original ratings are grouped into three classes:

| Original rating | Sentiment | Encoded label |
|---|---|---:|
| 1–4 | Negative | 0 |
| 5–6 | Neutral | 1 |
| 7–10 | Positive | 2 |

The task is therefore a **three-class text-classification problem**.

## Model results

The final recorded evaluation in the notebook uses 53,766 test examples.

| Metric | Result |
|---|---:|
| Test accuracy | **78.68%** |
| Test loss | 0.5574 |
| Cohen's kappa | 0.527 |
| Quadratic-weighted Cohen's kappa | 0.620 |
| Macro F1-score | 0.54 |
| Weighted F1-score | 0.75 |

### Per-class performance

| Sentiment | Precision | Recall | F1-score | Test examples |
|---|---:|---:|---:|---:|
| Negative | 0.68 | 0.71 | 0.69 | 13,497 |
| Neutral | 0.33 | 0.02 | 0.04 | 4,829 |
| Positive | 0.83 | 0.92 | 0.87 | 35,440 |

**Key finding:** The model performs best on positive reviews, but it has difficulty identifying neutral reviews. Neutral-class recall is only 0.02, meaning that the model detects very few of the actual neutral examples. The accuracy should therefore not be considered on its own; the class-level metrics reveal the imbalance in model performance.

## Methodology

The notebook follows these main steps:

1. **Text cleaning**
   - Remove non-alphabetic characters and HTML entities.
   - Convert review text to lowercase.
2. **Text preprocessing**
   - Lemmatize words using NLTK's WordNet lemmatizer.
   - Remove English stopwords.
3. **Label preparation**
   - Convert the original 1–10 ratings into three sentiment classes.
4. **Tokenization**
   - Use a Keras tokenizer with a vocabulary limit of 5,000 words.
   - Convert reviews to integer sequences.
   - Pad or truncate sequences to 100 tokens.
5. **Model training**
   - Train an embedding + LSTM + dense neural network.
   - Use Adam optimization and categorical cross-entropy.
   - Use early stopping based on validation loss.
6. **Evaluation**
   - Evaluate the model on the test set.
   - Review accuracy, loss, classification report, confusion matrix, and Cohen's kappa.

## Model architecture

The final model is a sequential neural network with the following layers:

| Layer | Configuration |
|---|---|
| Embedding | Input vocabulary: 5,000; embedding dimension: 16 |
| LSTM | 16 units; dropout: 0.2; recurrent dropout: 0.2 |
| Dense output | 3 units; softmax activation |

Training configuration recorded in the notebook:

- Optimizer: Adam
- Loss function: Categorical cross-entropy
- Batch size: 32
- Maximum epochs: 10
- Validation split: 20%
- Early stopping: monitors validation loss, patience 1, restores best weights

## Repository contents

```text
.
├── drug_review.ipynb
├── drug_review_with_analysis.ipynb
└── README.md
```

- `drug_review.ipynb` — Original analysis notebook.
- `drug_review_with_analysis.ipynb` — Notebook with an additional final analysis and conclusion section.
- `README.md` — Project documentation.

Add the dataset files separately if their licence and terms of use allow redistribution. Do not commit private, restricted, or otherwise unlicensed data.

## Requirements

The notebook uses Python and the following main libraries:

- NumPy
- pandas
- Matplotlib
- scikit-learn
- TensorFlow / Keras
- NLTK

Install the main dependencies with:

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow nltk jupyter
```

NLTK resources used by the notebook:

```python
import nltk

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("omw-1.4")
nltk.download("stopwords")
```

Exact package versions are not recorded in the notebook. For reproducible results, use a compatible Python environment and record the versions used in your own run.

## Data setup

The notebook expects two pandas DataFrames to be available before the preprocessing cells run:

- `traindata`
- `testdata`

Both DataFrames are expected to contain at least a `review` column and a `rating` column. The notebook also displays fields such as `uniqueID`, `drugName`, `condition`, `date`, and `usefulCount`.

**Important:** The uploaded notebook does not contain a complete dataset-loading step. You must obtain the dataset from its original, permitted source and add the appropriate loading code before running the notebook from top to bottom. Update this section with the dataset source, licence, and exact file names when known. Do not assume that the data is included in this repository.

## Running the project

1. Clone or download this repository.
2. Create and activate a Python virtual environment.
3. Install the dependencies listed above.
4. Obtain the dataset from its permitted source.
5. Add or adapt the data-loading code so that `traindata` and `testdata` are created.
6. Open `drug_review_with_analysis.ipynb` in Jupyter Notebook or JupyterLab.
7. Run the notebook cells in order.

The notebook currently contains environment-specific installation commands and assumes that the data variables already exist. These should be adapted to your local environment before expecting a clean, end-to-end run.

## Important implementation note

The notebook calculates balanced class weights for the three classes. However, the final `model.fit()` call does **not** pass `class_weight=dict_class_weights`. Consequently, the final recorded test metrics should not be presented as results from class-weighted training. To run that experiment, pass the class-weight dictionary to `model.fit()` and evaluate the newly trained model separately.

For example:

```python
history = model.fit(
    train_sequences,
    train_y,
    epochs=epochs,
    batch_size=32,
    validation_split=0.2,
    callbacks=[callbackmethod],
    class_weight=dict_class_weights
)
```

This is a suggested experiment, not the configuration that produced the results reported above.

## Limitations and future work

- Neutral reviews are poorly detected; improving minority-class recall is the main priority.
- Stopword removal can remove important negation terms. Review the stopword list and preserve words such as "not" where appropriate.
- The 100-token sequence limit may discard useful information from longer reviews.
- The 5,000-word vocabulary may omit relevant medical vocabulary.
- Ratings are used as proxies for sentiment and may not always match the sentiment expressed in the review text.
- Compare class weighting, tuned weights, TF-IDF baselines, and bidirectional LSTM models.
- Add fixed random seeds, dataset provenance, and exact dependency versions for reproducibility.

## Disclaimer

This is an educational machine-learning project for review sentiment classification. Predictions reflect patterns in user-generated text and ratings. They must not be used to make decisions about prescribing, stopping, or changing medication, or to assess the clinical safety or effectiveness of a drug.

## Author

Add your name, GitHub profile, and any project/course context here if you wish.
