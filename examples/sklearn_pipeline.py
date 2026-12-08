"""Use LightPFN in a scikit-learn pipeline, cross-validation and grid search.

    python examples/sklearn_pipeline.py
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lightpfn import LightPFNClassifier

X, y = load_breast_cancer(return_X_y=True)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
pipe = make_pipeline(StandardScaler(), LightPFNClassifier(n_estimators=1, random_state=0))

scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
print(f"Mean cross-validation AUC: {scores.mean():.4f}")

search = GridSearchCV(pipe, {"lightpfnclassifier__n_estimators": [1, 4]}, cv=cv, scoring="neg_log_loss")
search.fit(X, y)
print("Best n_estimators:", search.best_params_["lightpfnclassifier__n_estimators"])
print(f"Mean cross-validation log loss: {-search.best_score_:.4f}")
