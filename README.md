# ML_using_titanic
# Titanic Survival: Baseline (Level 1)

## Project
The project is to make a model worth trusting on the prediction of Titanic survivors. This is the starting phase: a clear baseline for comparison with further improved models.

## Dependencies
- scikit-learn: `pip install scikit-learn`
- pandas: `pip install pandas`

## How to run
1. Download `train.csv` from the Kaggle "Titanic - Machine Learning from Disaster" competition page.
2. Place it in: The same folder as the notebook.
3. Open and run the notebook.

## Data
The data is `train.csv` from the Kaggle "Titanic - Machine Learning from Disaster" competition. It is not included in this repository because the competition rules don't allow redistributing the data.

## Baseline result
The DummyClassifier with `most_frequent` scores 61.45% accuracy on the test set. It predicts non-survivor (0) for every passenger, so the score equals the share of non-survivors in the test set. This is the score future models must beat to be considered useful.

## Decisions
- **most_frequent:** It predicts the majority class from the training labels, so it's the simplest possible guess to compare against.
- **Stratified 80/20 split:** It keeps the survival ratio the same in train and test, so the test score reflects the real class balance.
- **Accuracy as the headline metric:** The brief asks for one accuracy number, and this baseline only needs to show how many predictions are correct.

## Limits
This baseline ignores all features, so it doesn't show how a real model would use passenger information to predict survival. Its score also depends on the class balance of this dataset.


## Level 2: Comparing three models

**Setup.** All models use the same 80/20 stratified split as Level 1, with `random_state=42`. Each model is trained on the training set and scored on the same test set of 179 rows. The DummyClassifier is included as a baseline.

**Models.**
- **DummyClassifier (most_frequent):** predicts the most common training label for every passenger and ignores the features.
- **Logistic Regression:** gives each passenger a survival probability from a weighted sum of the features. It assumes the features relate linearly to the log-odds of survival.
- **Decision Tree:** splits the data with if-then rules, one feature at a time. With default settings it grows until it fits the training data closely, so it can overfit.
- **SVC:** finds the decision boundary (hyperplane) that separates the classes, using the closest points from each class. It needs features on similar scales, which is why `Age` and `Fare` were scaled.

**Metric.** I use F1 for the survived class as the headline metric. The survived class is the one that matters for Titanic. Precision captures false survival predictions, recall captures survivors the model misses, and F1 balances the two. I also report accuracy.

**Results.**

| Model | Accuracy (%) | F1 survived (%) |
|---|---|---|
| DummyClassifier (most_frequent) | 61.45 | 0.00 |
| LogisticRegression | 81.01 | 74.24 |
| DecisionTreeClassifier (random_state=42) | 82.12 | 75.76 |
| SVC | 82.68 | 75.59 |

SVC has the highest accuracy (82.68%), and the Decision Tree has the highest F1 (75.76%).

**Noise.** One passenger on 179 test rows is about 0.56 points. The SVC–DT accuracy gap is one passenger, the LR–SVC gap is about three, and the DT–SVC F1 gap is under one passenger. On this split, I can't tell whether DT is really better than SVC.

**Limits.** All models use default parameters with no tuning. One split can't show whether the ranking would hold on other data.


## Level 3: Feature engineering, cross-validation, and tuning

**Engineered features.**
- **Family_Size:** `SibSp + Parch + 1`, grouped into Alone (1), Small family (2 to 4), and Large family (5 and up). The groups follow the survival rates on the training set, where survival drops sharply at family size 5.
- **Child:** 1 if `Age < 13`, otherwise 0. On the training set, children have a 60% survival rate against about 36% for everyone else.

Both features are built with the same rule on the training and test sets. The age and fare columns are scaled with a scaler fitted on the training set only.

**Cross-validation.** All scores come from 10-fold cross-validation on the training set (`cv=10`, `scoring='accuracy'`). The test set is not used for any choice in this level.

**Before and after the features.** Each model was scored on the base features and on the engineered features, using the same folds.

| Model | Base features | Engineered features |
|---|---|---|
| LogisticRegression | 0.7921 ± 0.0434 | 0.7936 ± 0.0434 |
| SVC | 0.8217 ± 0.0334 | 0.8259 ± 0.0328 |
| DecisionTree | 0.7797 ± 0.0565 | 0.7824 ± 0.0600 |

The engineered features changed each score by less than half a point, which is well inside the spread. They did not produce a measurable improvement on this data.

**Hyperparameter tuning.** Each model was tuned with `GridSearchCV` (`cv=10`, `scoring='accuracy'`) on the engineered features.

| Model | Best parameters | Untuned (engineered) | Tuned |
|---|---|---|---|
| LogisticRegression | C=1, penalty=l1 | 0.7936 ± 0.0434 | 0.7978 ± 0.0377 |
| SVC | C=1, kernel=rbf, gamma=auto | 0.8259 ± 0.0328 | 0.8273 ± 0.0327 |
| DecisionTree | criterion=gini, max_depth=5, min_samples_leaf=5 | 0.7824 ± 0.0600 | 0.8258 ± 0.0427 |

Tuning helped the decision tree the most (about 4 points). It barely changed LR and SVC.

**Conclusion.** The engineered features and tuning did not produce a clear gain over the untuned models. SVC and the tuned decision tree are tied within the noise of this data, and SVC has the smaller spread, so it is the most stable choice. LR trails by about 3 points, roughly one standard deviation, so the gap is suggestive, not conclusive.

**Limits.** All results come from one training set with 712 rows. The engineered features were chosen from training-set survival rates, and the test set was used only once, for the final evaluation. The conclusions would need a larger sample to confirm.
