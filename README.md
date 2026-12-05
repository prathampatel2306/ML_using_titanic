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

**Conclusion.** No model is carried forward. Level 3 is not part of this submission, so the Level 2 comparison on this split is the final result. Neither DT nor SVC can be called the better model from this data.

**Limits.** All models use default parameters with no tuning. One split can't show whether the ranking would hold on other data.
