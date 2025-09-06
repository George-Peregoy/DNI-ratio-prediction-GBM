# DNI Ratio Prediction using NumPy based GBM
Direct normal irradiation prediction using a decision tree
and GBM built from scratch in NumPy.

## Installation
Requires Python 3.11.9

Install dependencies:
```bash
pip install -r requirements.txt
```

## Project structure
```
Project/
├─ data/
│  ├─ raw_data/
│  │  └─ solar_raw.json
│  └─ processed_data/
│     ├─ training_data.csv
│     ├─ validation_data.csv
│     └─ testing_data.csv
├─ models/
│  ├─ decision_tree.pkl
│  └─ GBM.pkl
├─ src/
│  ├─ __init__.py
│  ├─ fetch_data.py
│  ├─ GBM.py
│  ├─ preprocessing.py
│  └─ training.py
├─ tests/
│  ├─ __init__.py
│  └─ test_models.py
├─ .env                       # Mentioned but not committed
├─ README.md
├─ requirements.txt
└─ .gitignore
```

## How to use
1. (optional if `processed_data/` exists) Preprocess raw data:
`python src/preprocessing.py`

2. Train models:
`python -m src.training`

3. Test models:
`python -m tests.test_models`

## Results
All loss is reported in original units using RMSE.
Models were compared to sk learn models during validation and attained nearly 
identical results.

### Decision tree
- validation loss: 0.0809
- validation R²: 0.9670

- testing loss: 0.0961
- testing R²: 0.9579

### GBM
- validation loss: 0.0446
- validation R²: 0.9900

- testing loss: 0.0057
- testing R²: 0.9743

## Acknowledgment 
Dataset sourced from [OpenWeatherMap](https://openweathermap.org/)

## Author
George Peregoy
