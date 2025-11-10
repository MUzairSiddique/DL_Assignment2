# Deep Learning Assignment 2 — Clause Similarity Detection

This project implements two deep learning models (BiLSTM and BiLSTM + Attention) to detect semantic similarity between legal clauses.

## 🧠 Models
1. **BiLSTM Baseline Model**
2. **BiLSTM + Attention Mechanism**

Both trained on 395 clause types (~150k samples).

## 📊 Performance
| Model | Accuracy | ROC-AUC |
|--------|-----------|---------|
| BiLSTM | 0.9989 | 0.9997 |
| BiLSTM + Attention | 0.9864 | 0.9974 |

## ⚙️ How to Run
```bash
pip install tensorflow pandas scikit-learn numpy
python bilstm_model.py
python attention_model.py

