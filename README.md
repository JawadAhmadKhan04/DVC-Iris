# Iris Classification Pipeline with DVC

This project implements a machine learning pipeline for classifying the Iris dataset using DVC (Data Version Control) for pipeline management and reproducibility.

## Project Overview

The pipeline consists of four main stages:
1. **Data Acquisition**: Downloads the Iris dataset from scikit-learn
2. **Data Preprocessing**: Cleans and prepares the data
3. **Feature Engineering**: Creates additional features based on configuration
4. **Model Training**: Trains a logistic regression model and evaluates performance

## Features

- **Reproducible Pipeline**: Managed with DVC for consistent execution
- **Configurable Parameters**: Model and feature engineering parameters in `model_params.yaml`
- **Version Control**: Data and models tracked with DVC
- **Modular Code**: Each pipeline stage in separate Python scripts

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd iris-dvc
   ```

2. Create and activate virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Initialize DVC (if not already done):
   ```bash
   dvc init
   ```

## Usage

### Run the Full Pipeline

Execute all stages of the pipeline:
```bash
dvc repro
```

### Run Individual Stages

You can run specific stages manually:
```bash
# Get data
python src/get_data.py

# Preprocess data
python src/preprocess_data.py

# Feature engineering
python src/feature_engineering.py

# Train model
python src/train_model.py
```

### View Pipeline Status

Check the status of pipeline stages:
```bash
dvc status
```

### Visualize Pipeline

View the pipeline DAG:
```bash
dvc dag
```

## Configuration

Parameters are defined in `model_params.yaml`:

```yaml
data:
  test_size: 0.2
  random_state: 42

train:
  max_iter: 200

features:
  use_sepal_ratio: true
  use_petal_ratio: true
```

- `data.test_size`: Fraction of data for testing
- `data.random_state`: Random seed for reproducibility
- `train.max_iter`: Maximum iterations for logistic regression
- `features.use_sepal_ratio`: Whether to add sepal length/width ratio feature
- `features.use_petal_ratio`: Whether to add petal length/width ratio feature

## Project Structure

```
iris-dvc/
├── dvc.yaml              # Pipeline definition
├── model_params.yaml     # Model and feature parameters
├── requirements.txt      # Python dependencies
├── .gitignore           # Git ignore rules
├── data/                # Data directory (DVC tracked)
│   ├── raw/            # Raw data
│   ├── processed/      # Preprocessed data
│   ├── features/       # Engineered features
│   └── metrics/        # Model metrics
├── models/             # Trained models (DVC tracked)
├── src/                # Source code
│   ├── get_data.py     # Data acquisition script
│   ├── preprocess_data.py    # Data preprocessing
│   ├── feature_engineering.py # Feature creation
│   └── train_model.py  # Model training
└── venv/               # Virtual environment (ignored)
```

## Dependencies

- pandas: Data manipulation
- scikit-learn: Machine learning algorithms and datasets
- pyyaml: YAML configuration parsing

## DVC Commands

Common DVC commands for this project:

- `dvc repro`: Run the pipeline
- `dvc status`: Check pipeline status
- `dvc dag`: Visualize pipeline graph
- `dvc params diff`: Compare parameter changes
- `dvc metrics diff`: Compare metrics across runs

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test the pipeline: `dvc repro`
5. Commit your changes
6. Push to your fork
7. Create a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.