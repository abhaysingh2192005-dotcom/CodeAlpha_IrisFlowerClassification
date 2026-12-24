# Iris Flower Classification

Classify three iris species using four flower measurements. The built-in sklearn dataset is used. A stratified 80/20 split evaluates a random forest on unseen data.

## Run

```bash
pip install -r requirements.txt
python main.py
```

Run from this project folder. Graphs are saved in `outputs/`. Alternatively open `project.ipynb` in Jupyter.

## Verified results

```text
   sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)
0                5.1               3.5                1.4               0.2
1                4.9               3.0                1.4               0.2
2                4.7               3.2                1.3               0.2
3                4.6               3.1                1.5               0.2
4                5.0               3.6                1.4               0.2
Missing values: 0
Accuracy: 0.9
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        10
  versicolor       0.82      0.90      0.86        10
   virginica       0.89      0.80      0.84        10

    accuracy                           0.90        30
   macro avg       0.90      0.90      0.90        30
weighted avg       0.90      0.90      0.90        30

Example prediction: setosa

```
