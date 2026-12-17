import numpy as np
import pandas as pd

def generate_student_data(n=5000, random_state=42):
    """Generate simulated historical-style student performance records."""
    rng = np.random.default_rng(random_state)
    study = np.clip(rng.normal(3.5, 1.5, n), 0.2, 9.0)
    attendance = np.clip(rng.normal(82, 12, n), 35, 100)
    previous = np.clip(rng.normal(65, 15, n), 15, 98)
    assignment = np.clip(rng.normal(70, 16, n), 10, 100)
    sleep = np.clip(rng.normal(7.0, 1.1, n), 3.5, 10)
    participation = rng.integers(1, 11, n)
    internet = rng.choice(["Yes", "No"], n, p=[0.88, 0.12])
    extracurricular = rng.choice(["Yes", "No"], n, p=[0.42, 0.58])
    semester = rng.choice(["Fall", "Spring"], n)

    # A transparent simulated relationship plus random variation.
    noise = rng.normal(0, 6, n)
    final = (
        8.0 + 2.6 * study + 0.17 * attendance + 0.25 * previous
        + 0.22 * assignment + 1.1 * participation
        + 0.8 * np.minimum(sleep, 8) - 0.5 * np.maximum(sleep - 8, 0)
        + np.where(internet == "Yes", 1.2, -1.0)
        + np.where(extracurricular == "Yes", 0.8, 0)
        + noise
    )
    final = np.clip(final, 0, 100)

    return pd.DataFrame({
        "Study_Hours_Per_Day": np.round(study, 2),
        "Attendance_Percentage": np.round(attendance, 2),
        "Previous_Semester_Marks": np.round(previous, 2),
        "Assignment_Average": np.round(assignment, 2),
        "Sleep_Hours": np.round(sleep, 2),
        "Participation_Score": participation,
        "Internet_Access": internet,
        "Extracurricular_Activities": extracurricular,
        "Semester": semester,
        "Final_Marks": np.round(final, 2)
    })
