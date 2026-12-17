# Smart Student Performance Analysis and Prediction Using Machine Learning

A reproducible mini-project that explores student learning indicators and predicts final marks using supervised machine learning.

## Important dataset note
The project uses **synthetic (simulated) student records** generated with Python. They are designed to resemble historical academic records for demonstrating data analysis and machine learning. They are not real student records and should not be used to make real academic decisions.

## Models
- Linear Regression
- Decision Tree Regressor

## Run the project
```bash
pip install -r requirements.txt
python main.py
```

The run generates the dataset, performs exploratory analysis, trains both models, evaluates them, saves the best model, and creates figures and result tables under `data/`, `models/`, and `reports/`.

## Main features
Study hours, attendance, previous semester marks, assignment average, sleep hours, participation score, internet access, and extracurricular participation are used to predict final marks.

## Reproducibility
A fixed random seed is used so the synthetic dataset and train/test split can be reproduced.
