# Employee Churn Prediction

Exploring why employees leave a company and predicting who is likely to leave, using clustering and a gradient boosting classifier. Built in April 2022 as a bootcamp project.

## Data

`HR_comma_sep.csv`: 14,999 employee records with no missing values. Features are satisfaction level, last evaluation score, number of projects, average monthly hours, years at the company, work accidents, promotion in the last five years, department and salary band. The target, `left`, shows whether the employee left (3,571 employees, about 23%).

[Source: add the dataset link here]

## Approach

1. **Exploratory analysis.** Compared employees who left with those who stayed, and plotted each feature by outcome.
2. **Cluster analysis.** Ran k-means (k = 3) on satisfaction and evaluation scores for employees who left.
3. **Preprocessing.** Label encoded department and salary, then made a 70/30 train/test split.
4. **Model.** Trained a gradient boosting classifier with default settings and evaluated it on the test set.

## Findings

- Employees who left had lower average satisfaction (0.44 vs 0.67) and were less likely to have had a promotion in the last five years.
- Leaving was most common around three years at the company. Employees with six or more years rarely left.
- Employees with very few projects (2), or very many (6 to 7), were more likely to leave than those with 3 to 5.
- Leavers formed three groups: high satisfaction with high evaluation, low satisfaction with high evaluation, and moderate scores on both.

## Results

| Metric | Test set |
|---|---|
| Accuracy | 0.972 |
| Precision | 0.958 |
| Recall | 0.921 |

## Limitations

- There's a single model, with no baseline (such as logistic regression) to compare against.
- Default hyperparameters, a single train/test split and no cross-validation.
- The classes are imbalanced (23% left), so precision and recall matter more than accuracy here.
- The dataset is widely used and likely simulated, so results may not transfer to a real organisation.

## Run it

```bash
pip install pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook Employee_Churn.ipynb
```

Place `HR_comma_sep.csv` in the same folder as the notebook.
