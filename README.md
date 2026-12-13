# Week 02 — Mathematics & Statistics for Machine Learning

## Project
**Mathematics & Statistics for Machine Learning: Study-time Statistics**

This project completes the visible Week 02 requirements using Python, NumPy, and Matplotlib.

## Dataset and provenance
The dataset is a **self-created synthetic sample of 8 paired observations**, following the assignment's example values:

- Study hours: `[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`
- Quiz marks: `[42, 48, 55, 62, 68, 74, 81, 88]`

No external dataset or downloaded file is used.

## Requirements
- Python 3.9+
- NumPy
- Matplotlib

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The script prints the calculations and writes:
- `outputs/results.json` — calculated statistics and model results
- `outputs/sample_data.csv` — the paired sample data
- `outputs/gradient_descent_loss.png` — loss versus iteration plot

## What is implemented
1. Mean and median for both variables.
2. Population variance and sample variance, with population and sample standard deviations.
3. Dot product for two small vectors.
4. Sample covariance and Pearson correlation for the paired observations.
5. Gradient descent for a one-feature linear model using learning rates `0.01` and `0.1`.
6. Outlier sensitivity test: replace the final study-hour value `5.0` with `25.0`.
7. Constant-vector test using eight values equal to `5`; zero-standard-deviation handling avoids division by zero and returns an undefined correlation (`null`).
8. Actual outputs are saved in the `outputs/` directory.

## Key observations
- The sample has a strong positive association between study hours and quiz marks. This is correlation, not proof that study time caused the marks.
- The outlier increases the mean and variance substantially, while the median changes less.
- A constant vector has zero variance and standard deviation. Pearson correlation is undefined for it, so the program returns `None` in Python / `null` in JSON rather than dividing by zero.
- The loss plot compares the two learning rates. The input feature is standardized internally so both rates can be compared on a stable scale.

## Variance convention
- Population variance uses denominator `n` (`ddof=0`).
- Sample variance and sample covariance use denominator `n-1` (`ddof=1`).
- Both conventions are reported explicitly to avoid ambiguity.

## Folder structure

```text
week-02-study-time-statistics/
├── main.py
├── README.md
├── requirements.txt
└── outputs/
    ├── gradient_descent_loss.png
    ├── results.json
    └── sample_data.csv
```

## Note about assignment-specific walkthrough inputs
The screenshots provided show that the Sheet 3 walkthrough should be reproduced using its supplied sample data/code, and that Sheet 5 contains the detailed independent-task acceptance criteria. Those exact Sheet 3 and Sheet 5 contents were not included in the screenshots. This project therefore implements the concrete requirements and examples visible in the Week 02 submission page. Before claiming exact reproduction of the Sheet 3 walkthrough or full compliance with any additional Sheet 5-only configuration, compare those materials and adjust the inputs if they differ.
