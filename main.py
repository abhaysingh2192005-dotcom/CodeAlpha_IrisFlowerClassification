from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

iris = load_iris(as_frame=True)
X = iris.data
y = iris.target
print(X.head())
print('Missing values:', X.isna().sum().sum())
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print('Accuracy:', accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions, target_names=iris.target_names))
Path('outputs').mkdir(exist_ok=True)
ConfusionMatrixDisplay.from_predictions(y_test, predictions, display_labels=iris.target_names, cmap='Blues')
plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png')
plt.close()
for i, species in enumerate(iris.target_names):
    plt.scatter(X.loc[y == i].iloc[:, 2], X.loc[y == i].iloc[:, 3], label=species)
plt.xlabel('Petal length (cm)')
plt.ylabel('Petal width (cm)')
plt.legend()
plt.tight_layout()
plt.savefig('outputs/species.png')
plt.close()
sample = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=X.columns)
print('Example prediction:', iris.target_names[model.predict(sample)[0]])
