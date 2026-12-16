import os
import pandas as pd
import numpy as np

SCHEMA = {
    'types': {
        'age': 'int',
        'workclass': 'category',
        'fnlwgt': 'int',
        'education': 'category',
        'education-num': 'int',
        'marital-status': 'category',
        'occupation': 'category',
        'relationship': 'category',
        'race': 'category',
        'sex': 'category',
        'capital-gain': 'int',
        'capital-loss': 'int',
        'hours-per-week': 'int',
        'native-country': 'category',
        'income': 'category'
    },
    'ranges': {
        'age': (17, 90),
        'hours-per-week': (1, 99),
        'capital-gain': (0, 99999),
        'capital-loss': (0, 4356)
    }
}


def validate_dataset(df: pd.DataFrame, report_save_path: str = None) -> dict:
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("UCI ADULT DATASET VALIDATION REPORT")
    report_lines.append("Course: Machine Learning [CII5SE039CI] - Vistula University")
    report_lines.append(f"Total Rows: {len(df)}, Total Columns: {len(df.columns)}")
    report_lines.append("=" * 70)

    violations = {
        'type_violations': {},
        'range_violations': {},
        'missing_values': {},
        'question_mark_counts': {}
    }

    report_lines.append("\n1. SCHEMA & TYPE VALIDATION:")
    for col, expected_type in SCHEMA['types'].items():
        if col not in df.columns:
            msg = f"Column missing: {col}"
            report_lines.append(f"  [ERROR] {msg}")
            violations['type_violations'][col] = msg
            continue

        actual_dtype = str(df[col].dtype)
        is_valid = True
        if expected_type == 'int':
            is_valid = pd.api.types.is_numeric_dtype(df[col]) and df[col].dropna().mod(1).eq(0).all()
        elif expected_type == 'category':
            is_valid = isinstance(df[col].dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(df[col].dtype)

        status = "OK" if is_valid else "TYPE MISMATCH"
        report_lines.append(f"  - {col:<18}: Expected {expected_type:<8} | Actual {actual_dtype:<15} [{status}]")
        if not is_valid:
            violations['type_violations'][col] = f"Expected {expected_type}, got {actual_dtype}"

    report_lines.append("\n2. VALUE RANGE CHECKS:")
    for col, (min_val, max_val) in SCHEMA['ranges'].items():
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors='coerce')
        out_of_bounds = df[(vals < min_val) | (vals > max_val)]
        count = len(out_of_bounds)
        observed_min = vals.min()
        observed_max = vals.max()
        report_lines.append(
            f"  - {col:<18}: Allowed [{min_val}, {max_val}] | Observed [{observed_min}, {observed_max}] | Violations: {count}"
        )
        violations['range_violations'][col] = {
            'count': count,
            'min': float(observed_min),
            'max': float(observed_max),
            'allowed': (min_val, max_val)
        }

    report_lines.append("\n3. MISSING VALUE AUDIT (Null policy: '?' means missing):")
    for col in df.columns:
        nan_count = int(df[col].isna().sum())
        if isinstance(df[col].dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(df[col].dtype):
            q_mask = df[col].astype(str).str.strip() == '?'
            q_count = int(q_mask.sum())
        else:
            q_count = 0

        total_missing = nan_count + q_count
        pct = (total_missing / len(df)) * 100.0
        violations['missing_values'][col] = nan_count
        violations['question_mark_counts'][col] = q_count

        if total_missing > 0:
            report_lines.append(
                f"  - {col:<18}: NaN={nan_count:<5} | '?'={q_count:<5} | Total Missing={total_missing:<5} ({pct:.2f}%)"
            )

    report_lines.append("\n4. CONCLUSION:")
    range_errors = sum(item["count"] for item in violations["range_violations"].values())
    report_lines.append(f"  Schema errors: {len(violations['type_violations'])}, range errors: {range_errors}")
    report_lines.append("  No rows removed.")
    report_lines.append("=" * 70)

    report_text = "\n".join(report_lines)
    print(report_text)

    if report_save_path:
        os.makedirs(os.path.dirname(report_save_path), exist_ok=True)
        with open(report_save_path, "w", encoding="utf-8") as f:
            f.write(report_text + "\n")
        print(f"\n[Saved] Validation report written to: {report_save_path}")

    return violations
