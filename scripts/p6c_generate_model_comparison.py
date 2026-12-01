'''Creates the model comparison chart for the final report from the saved result files. Run from the repository root with "python -m scripts.p6c_plot_model_comparison".'''

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lib.constants import (
  DISTILBERT_REPORT_PATH,
  LOGISTIC_REGRESSION_REPORT_PATH,
  MODEL_COMPARISON_IMAGE_PATH,
  MODEL_COMPARISON_DATA_PATH,
  WORD_EMBEDDINGS_CLASSIFICATION_REPORT_PATH,
  WORD_EMBEDDINGS_METRICS_PATH,
)
from lib.ml_helpers import print_and_write

OUTPUT_TEXT_PATH = Path(MODEL_COMPARISON_DATA_PATH)
OUTPUT_IMAGE_PATH = Path(MODEL_COMPARISON_IMAGE_PATH)
CLASSES = ['negative', 'neutral', 'positive']
METRICS = ['Accuracy', 'Macro F1', 'Negative F1', 'Neutral F1', 'Positive F1']

def _text_report_scores(path):
  '''Reads accuracy and F1 scores from a sklearn style text report.'''
  text = Path(path).read_text().lower()
  f1 = {}
  for name in CLASSES + ['macro avg']:
    # Row format: name precision recall f1 support
    match = re.search(rf'^\s*{name}\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', text, re.M)
    f1[name] = float(match.group(3))
  accuracy = re.search(r'(?:test accuracy:|^\s*accuracy)\s+([\d.]+)', text, re.M)
  return [float(accuracy.group(1)), f1['macro avg']] + [f1[name] for name in CLASSES]

def _word_embedding_scores():
  report = pd.read_csv(WORD_EMBEDDINGS_CLASSIFICATION_REPORT_PATH, index_col = 0)
  report.index = report.index.str.lower()
  return [report.loc['accuracy', 'precision'], report.loc['macro avg', 'f1-score']] + [
    report.loc[name, 'f1-score'] for name in CLASSES
  ]

def _baseline_scores():
  '''The majority baseline always predicts positive, so only positive gets a nonzero F1.'''
  metrics = pd.read_csv(WORD_EMBEDDINGS_METRICS_PATH, index_col = 0)
  accuracy = metrics.loc['Majority baseline', 'Accuracy']
  positive_f1 = 2 * accuracy / (1 + accuracy)
  return [accuracy, metrics.loc['Majority baseline', 'F1_macro'], 0.0, 0.0, positive_f1]

def main():
  if not OUTPUT_TEXT_PATH.exists():
    models = [
      ('Majority baseline', _baseline_scores(), '#a3a29b'),
      ('GloVe + Gaussian NB', _word_embedding_scores(), '#2a78d6'),
      ('TF-IDF + Logistic Regression', _text_report_scores(LOGISTIC_REGRESSION_REPORT_PATH), '#eb6834'),
      ('DistilBERT + MLP', _text_report_scores(DISTILBERT_REPORT_PATH), '#1baf7a'),
    ]
    
    x = np.arange(len(METRICS))
    width = 0.2
    fig, ax = plt.subplots(figsize = (9, 4.5), layout = 'constrained')
    for i, (name, scores, color) in enumerate(models):
      positions = x + (i - 1.5) * width
      bars = ax.bar(positions, scores, width * 0.9, label = name, color = color)
      ax.bar_label(bars, labels = [f'{s:.2f}' for s in scores], fontsize = 7, padding = 2, color = '#444444')
    
    ax.set(
      xticks = x,
      xticklabels = METRICS,
      ylim = (0, 1.05),
      ylabel = 'Score on test set',
      title = 'Model comparison on held-out reviews (9,252 reviews)',
    )
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis = 'y', alpha = 0.2)
    ax.set_axisbelow(True)
    ax.legend(loc = 'upper center', bbox_to_anchor = (0.5, -0.1), ncol = 4, frameon = False)
    
    OUTPUT_TEXT_PATH.parent.mkdir(parents = True, exist_ok = True)
    OUTPUT_IMAGE_PATH.parent.mkdir(parents = True, exist_ok = True)
    
    with open(MODEL_COMPARISON_DATA_PATH, 'w', newline = '') as f:
      print_and_write(pd.DataFrame({name: scores for name, scores, _ in models}, index = METRICS).T.round(3), file = f)
    
    fig.savefig(OUTPUT_IMAGE_PATH, dpi = 200)
    plt.close(fig)
    
    print(f'Model comparison chart saved to {OUTPUT_IMAGE_PATH}')
  else:
    print(f'Model comparison chart already generated')

if __name__ == '__main__':
  main()
