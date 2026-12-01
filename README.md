# AI-Food-Reviews

This is the GitHub repository for the AI food review project for CSE 3521.

# Team Members

- [Ethan Boes](https://github.com/CaptainDeuce)
- [Max Wuchter](https://github.com/MWuchter)
- [Haodong Qiu](https://github.com/meteorfallground-ops)
- [Santosh Schaefer](https://github.com/santosh-sch)
- [Sulman Abdullahi](https://github.com/Sulmanabdullahi)

# Project Description

Our project will use the Amazon Fine Food Reviews dataset to build and evaluate a sentiment analysis system. We plan to use a shared sample of 50,000 reviews and convert the original star ratings into three sentiment categories: negative (1–2 stars), neutral (3 stars), and positive (4–5 stars).

We will preprocess the review text and apply TF-IDF and word embeddings as our features engineering methods to convert textual information into numerical representations. Next, we will implement two classical machine learning models, Naive Bayes and Gaussian Mixture Model (GMM), and compare their performance with a pre-trained transformer model, DistilBERT. We will evaluate the models using accuracy, precision, recall and F1-score.

Finally, we will develop and deploy a Streamlit web application that allows users to enter their own review text and view sentiment predictions from at least two trained models. Through this project, we aim to understand how different feature representations and model architectures influence the accuracy and efficiency of sentiment classification.

# Downloading Input Data

See [`data/downloading_and_sample_gen.md`](data/downloading_and_sample_gen.md).

# Installing Dependencies

If using windows, first run `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134` from the repository root. This provides for GPU accelerated DistilBERT training, which is required if you value your time (with a GPU it should only take a few minutes, with CPU training it takes longer (duration not fully tested but it appears to be ~10x slower than GPU at a minimum)).

Then, on all platforms including Windows, run `pip install -r requirements.txt` from the repository root. 

# Run GloVe + Gaussian Naive Bayes

With the sample CSV and `glove.6B.100d.txt` in `data-bin/`, run from the repo root:

```powershell
python -m scripts.p4_word_embeddings
```

The script classifies reviews as Negative (1–2 stars), Neutral (3), or Positive
(4–5), using a 70/10/20 train/validation/test split with seed 43. Variance smoothing
is selected using validation macro F1. Metrics, the three-class confusion matrix,
word-contribution chart, and misclassified examples are saved in
`results/word_embeddings/`. Precision, recall, and F1 use macro averaging.

# How to Retrain the Models (Full Results Regeneration)

To fully retrain the models and recalculate everything, delete the `models` and `results` folders, then delete the `data-bin/group_sample_seedXX.csv` file in `data-bin`. Then run `./scripts/a0_everything.ps1` from the repository root to regenerate all reports and retrain all models.

# Streamlit App (Local)

From the repository root, install the dependencies and start Streamlit with the same Python interpreter. In PowerShell, if you already have a `.venv`, run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If your Python environment is already active, use `python` in place of `.\.venv\Scripts\python.exe`. Open the **Local URL** printed in the terminal (usually `http://localhost:8501`).

Enter an English food review and click **Predict Sentiment** to see each model's negative, neutral, or positive prediction. First-time inference may need internet access to prepare the review sample, download GloVe vectors, and load the DistilBERT base model and tokenizer. See the [data preparation guide](data/downloading_and_sample_gen.md) if you want to prepare the sample and GloVe vectors in advance. Full results regeneration is only needed when you want to rebuild all training outputs.

# Streamlit App (Production)

The production Streamlit deployment doesn't include DistilBERT as running it crashes Streamlit.

Url: https://cse-3521-fall-26-team-beta-ai-food-reviews.streamlit.app/
