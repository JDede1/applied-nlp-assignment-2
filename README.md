# Applied NLP – Assignment 2  
**Due Date:** Jan 23, 2024  

## Objective  
This assignment uses the OffensEval dataset to practice supervised learning for text classification. The focus is on offensive language identification and categorization of offense types using scikit-learn.

---

## Subtasks  

### SubTask A: Binary Classification  
- Detect offensive vs. non-offensive tweets.  
- Metric: Accuracy & Binary F1.  

### SubTask B: Multiclass Classification  
- Categorize tweets into targeted (TIN), untargeted (UNT), or not offensive (NOT).  
- Metric: Micro F1 & Macro F1.  

---

## Steps  

1. **Text Representation (TF-IDF)**  
   - `TfidfVectorizer` to convert tweets into sparse vectors.  
   - Train/test split:  
     - Train shape: `(13240, 19083)`  
     - Test shape: `(860, 19083)`  

2. **Logistic Regression Models**  
   - Base Logistic Regression (`max_iter=1000`).  
   - Evaluate on subtasks A and B.  

3. **Handling Class Imbalance**  
   - Class weighting with `class_weight="balanced"`.  
   - Improved Binary F1 and Macro F1.  

4. **Adding Features (Sentiment)**  
   - Sentiment analysis column incorporated using `ColumnTransformer`.  
   - Features: TF-IDF + OneHotEncoded sentiment.  
   - Final shape: `(13240, 19086)`.  

---

## Repository Structure  
```

applied-nlp-assignment-2/
│── README.md
│── requirements.txt
│── .gitignore
│── Assignment2_Text_Classification.ipynb
└── Dataset/
├── train.tsv
└── test.tsv

```

---

## Setup Instructions  
```bash
cd applied-nlp-assignment-2
pip install -r requirements.txt
```

---

## Results (Expected)

### SubTask A

* Accuracy: ~0.79
* Binary F1: ~0.66

### SubTask B

* Micro F1: ~0.77
* Macro F1: ~0.62

---

## References

* OffensEval shared task: [https://sites.google.com/site/offensevalsharedtask/](https://sites.google.com/site/offensevalsharedtask/)
* scikit-learn documentation: [https://scikit-learn.org/stable/](https://scikit-learn.org/stable/)
* SemEval 2019 paper: [https://arxiv.org/abs/1903.08983](https://arxiv.org/abs/1903.08983)
