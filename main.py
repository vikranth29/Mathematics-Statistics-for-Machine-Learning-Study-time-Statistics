"""
Week 02: Mathematics & Statistics for Machine Learning
Study-time statistics practical assignment.

Run:
    python main.py

The script uses a small, self-created synthetic dataset (8 paired observations),
prints all requested calculations, saves machine-readable results, and creates
a gradient-descent loss plot.
"""
from pathlib import Path
import csv
import json
import math
import statistics
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

# Sample 8-value paired dataset from the assignment clarification.
study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

def describe(values):
    """Return descriptive statistics using population and sample conventions."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(np.mean(values))
    median = float(np.median(values))
    pop_var = float(np.var(values, ddof=0))
    sample_var = float(np.var(values, ddof=1)) if n > 1 else None
    return {
        "count": n,
        "mean": mean,
        "median": median,
        "population_variance": pop_var,
        "sample_variance": sample_var,
        "population_std_dev": math.sqrt(pop_var),
        "sample_std_dev": math.sqrt(sample_var) if sample_var is not None else None,
    }

def safe_correlation(x, y):
    """Pearson correlation; return None when either vector is constant."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y):
        raise ValueError("Correlation requires paired vectors of equal length.")
    if np.std(x, ddof=0) == 0 or np.std(y, ddof=0) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])

def gradient_descent(x, y, learning_rate, iterations=1000):
    """
    Fit y_hat = w*x + b by minimizing mean squared error.
    Features are standardized internally for stable, comparable learning rates.
    Returned w and b are converted back to original x units.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_mean = float(x.mean())
    x_scale = float(x.std(ddof=0))
    if x_scale == 0:
        raise ValueError("Gradient descent cannot fit a constant input feature.")
    z = (x - x_mean) / x_scale
    w, b = 0.0, float(y.mean())
    losses = []
    n = len(y)
    for _ in range(iterations):
        pred = w * z + b
        error = pred - y
        loss = float(np.mean(error ** 2))
        losses.append(loss)
        dw = (2.0 / n) * float(np.dot(error, z))
        db = (2.0 / n) * float(np.sum(error))
        w -= learning_rate * dw
        b -= learning_rate * db
    # Convert standardized model to original feature scale.
    original_w = w / x_scale
    original_b = b - original_w * x_mean
    final_loss = float(np.mean((original_w * x + original_b - y) ** 2))
    return {
        "learning_rate": learning_rate,
        "iterations": iterations,
        "slope": original_w,
        "intercept": original_b,
        "final_mse": final_loss,
        "losses": losses,
    }

def main():
    study_stats = describe(study_hours)
    marks_stats = describe(quiz_marks)

    # Paired observations: sample covariance uses n-1 in the denominator.
    covariance_matrix = np.cov(study_hours, quiz_marks, ddof=1)
    covariance = float(covariance_matrix[0, 1])
    correlation = safe_correlation(study_hours, quiz_marks)

    # Dot product example: two small vectors as requested.
    vector_a = np.array([1, 2, 3], dtype=float)
    vector_b = np.array([4, 5, 6], dtype=float)
    dot_product = float(np.dot(vector_a, vector_b))

    # Outlier sensitivity: change the final study-hour value from 5 to 25.
    outlier_hours = study_hours.copy()
    outlier_hours[-1] = 25.0
    outlier_comparison = {
        "original": describe(study_hours),
        "with_outlier_5_to_25": describe(outlier_hours),
    }

    # Constant-vector test and safe handling of zero standard deviation.
    constant_vector = np.array([5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
    constant_test = {
        "statistics": describe(constant_vector),
        "correlation_with_marks": safe_correlation(constant_vector, quiz_marks),
        "note": "Correlation is undefined because the constant vector has zero standard deviation.",
    }

    gd_001 = gradient_descent(study_hours, quiz_marks, learning_rate=0.01)
    gd_01 = gradient_descent(study_hours, quiz_marks, learning_rate=0.1)

    # Plot the loss history for both learning rates.
    plt.figure(figsize=(9, 5.5))
    plt.plot(gd_001["losses"], label="Learning rate = 0.01")
    plt.plot(gd_01["losses"], label="Learning rate = 0.1")
    plt.xlabel("Iteration")
    plt.ylabel("Mean squared error (MSE)")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plot_path = OUTPUTS / "gradient_descent_loss.png"
    plt.savefig(plot_path, dpi=160)
    plt.close()

    results = {
        "data_provenance": "Self-created synthetic sample of 8 paired observations, following the assignment's example values.",
        "study_hours": study_hours.tolist(),
        "quiz_marks": quiz_marks.tolist(),
        "study_hours_statistics": study_stats,
        "quiz_marks_statistics": marks_stats,
        "dot_product": {
            "vector_a": vector_a.tolist(),
            "vector_b": vector_b.tolist(),
            "result": dot_product,
        },
        "paired_observations": {
            "sample_covariance": covariance,
            "pearson_correlation": correlation,
            "interpretation": (
                "The sample shows a strong positive linear association: higher study hours "
                "are associated with higher quiz marks. Correlation does not establish causation."
            ),
        },
        "outlier_test": outlier_comparison,
        "constant_vector_test": constant_test,
        "gradient_descent": [
            {k: v for k, v in gd_001.items() if k != "losses"},
            {k: v for k, v in gd_01.items() if k != "losses"},
        ],
    }

    with (OUTPUTS / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    with (OUTPUTS / "sample_data.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["study_hours", "quiz_marks"])
        writer.writerows(zip(study_hours, quiz_marks))

    print("WEEK 02 — STUDY-TIME STATISTICS")
    print("=" * 42)
    print("Study-hour statistics:", json.dumps(study_stats, indent=2))
    print("Quiz-mark statistics:", json.dumps(marks_stats, indent=2))
    print(f"Dot product {vector_a.tolist()} · {vector_b.tolist()} = {dot_product:.2f}")
    print(f"Sample covariance = {covariance:.4f}")
    print(f"Pearson correlation = {correlation:.4f}")
    print("\nOutlier test (study hours 5.0 -> 25.0):")
    print("  Original mean / median / population variance:",
          f"{study_stats['mean']:.4f} / {study_stats['median']:.4f} / {study_stats['population_variance']:.4f}")
    changed = outlier_comparison["with_outlier_5_to_25"]
    print("  Outlier mean / median / population variance:",
          f"{changed['mean']:.4f} / {changed['median']:.4f} / {changed['population_variance']:.4f}")
    print("\nConstant-vector test:")
    print(json.dumps(constant_test, indent=2))
    print("\nGradient descent:")
    for model in (gd_001, gd_01):
        print(f"  lr={model['learning_rate']}: slope={model['slope']:.4f}, "
              f"intercept={model['intercept']:.4f}, final MSE={model['final_mse']:.4f}")
    print(f"\nSaved outputs to: {OUTPUTS}")

if __name__ == "__main__":
    main()
