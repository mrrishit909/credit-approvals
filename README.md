# Who gets a credit card?

690 credit card applications to a bank, with the real column names hidden (A1 to A15) and the bank's decision (+ or -, read as approved or refused). Can a model predict the decision,
and does it do any better than the simplest rule you could write? The honest answer needs care, because 690 rows is a small sample.

The questions follow DataCamp's "Predicting Credit Card Approvals" project and GeeksforGeeks' "Credit Card Approvals Analysis & Predictions": they use the same UCI dataset,
so one project answers both.

Build log: https://mrrishit909.github.io/projects/credit-approvals/

## Data

UCI Machine Learning Repository, "Credit Approval" (dataset 27; donated by J. R. Quinlan), licence CC BY 4.0. 690 applications: six numeric columns (A2, A3, A8, A11, A14, A15) and nine
categorical ones. The bank changed every column name and value to meaningless symbols to protect confidentiality, so what the columns mean is not known; the file does not say what + and -
mean, and approved and refused is the usual reading. 37 applications have a missing value. 14 KB, so the file is committed in `data/`; `download.py` refreshes it.

```
./venv/bin/pip install pandas numpy scipy scikit-learn certifi      # in a venv
./venv/bin/python download.py    # data/crx.data
./venv/bin/python analyze.py     # results/*
./venv/bin/python check.py
./venv/bin/python charts.py
```

## Steps

1. **Download** the file.
2. **Audit:** class balance, missing values, duplicates, and how each category of the categorical columns relates to the outcome. One column, A9 (t or f), stands out.
3. **Models:** the same 10 x 5-fold cross-validation folds for six contenders: always refuse; the one-line rule "approve if A9 = t"; logistic regression; logistic regression with its
   strength chosen by nested cross-validation; gradient boosting; a random forest. Missing values are filled in inside each fold. Accuracy and AUC per fold.
4. **Uncertainty:** the 50 fold scores are not independent (the training sets overlap), so intervals use the Nadeau-Bengio correction. Each model is compared with the rule on the same folds.
5. **Single columns:** how well each categorical column does alone (each category's majority outcome, learned on the training folds; a missing value counts as its own category).
6. **Check.** `check.py` recomputes 686 numbers: the audit from the raw file, every fold's accuracy and AUC from the saved predictions, the corrected intervals, the single-column
   rules, and the plain logistic regression refitted by hand on all 50 folds (it matches scikit-learn's predictions to 1.1e-6, after the solver's tolerance was tightened: at its default
   the difference was up to 0.005).
7. **Charts.**

## Results

- **The data:** 307 of 690 applications approved (44.5%). 37 have a missing value (67 cells, mostly in A14, A1, A2, A6 and A7). No duplicates.
- **One column nearly decides it.** 361 applications have A9 = t, and 78.7% of them were approved; of the 329 with A9 = f, 7.0% were. "Approve if A9 = t" is right on 85.5% of the applications.
- **The models barely beat it.** Accuracy (95% interval): always refuse 55.5%; the A9 rule 85.5% (83.2 to 87.9); logistic regression 86.1% (83.8 to 88.3); tuned logistic regression 85.9% (83.5 to
  88.3); gradient boosting 86.3% (83.8 to 88.8); random forest 87.4% (85.2 to 89.6). The best gain over the rule is 1.9 points, for the random forest (interval -0.2 to +3.9, p = 0.07);
  the others are 0.3 to 0.8 points with intervals that include zero.
- **On ranking they are better.** The models' AUC is 0.92 to 0.93; the rule's is 0.86 (it can only say yes or no). Where the decision is a yes or no, accuracy is the same within noise.
- **Other columns:** A10 alone gets 73.3%, A6 (14 values) 64.2%, A7 60.1%; the other five (A13, A1, A12, A4, A5) are within 0.3 points of refusing everyone (55.4% to 55.7%).

## Not done, and caveats

- The label is the bank's own past decision, not whether the customer repaid, so the models imitate the bank. The columns are anonymous, so nothing can be said about fairness: whether any column
  is a protected characteristic is unknown.
- 690 rows is small: the intervals are about 2.3 points either side, so differences of one or two points between models cannot be resolved. The corrected test is an approximation, and
  the repeats reuse the same applications, so a new sample would be needed to confirm any gain.
- The tuned logistic regression chooses its regularisation inside the folds (five values, 5-fold). Boosting uses scikit-learn's defaults and the forest 300 trees, each with a fixed seed; neither is tuned.
