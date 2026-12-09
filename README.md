# Machine Learning-Based Detection of Web Advertisements

## Project Overview

This project explores the use of machine learning for identifying web advertisements. It compares a traditional rule-based approach with a Naive Bayes classifier to evaluate whether machine learning can improve advertisement detection.

Traditional ad blockers often rely on predefined rules and filter lists to identify advertisements. Although useful, these rules may not recognize new or modified advertisements.

This project investigates whether a machine learning approach can provide a more effective way of classifying advertisement resources.

## Research Question

Can data mining make advertisement detection more adaptable and accurate than static rules?

## Objectives

- Develop a traditional rule-based approach for advertisement detection.
- Analyze a dataset containing webpage resource attributes.
- Identify features that can help distinguish advertisements from legitimate webpage content.
- Implement a Naive Bayes classifier.
- Compare both approaches using classification performance metrics.

## Approaches

### 1. Rule-Based Detection

The rule-based approach uses predefined conditions and advertising-related indicators to classify webpage resources.

It serves as the baseline for comparison with the machine learning approach.

### 2. Naive Bayes Classification

A Mixed Naive Bayes classifier is implemented using:

- Gaussian Naive Bayes for numerical features.
- Bernoulli Naive Bayes for binary features.

The classifier learns from labelled examples and predicts whether a resource belongs to the advertisement or legitimate content category.

## Dataset

The project uses the following publicly available dataset:

**Machine Learning Based Heterogeneous Web Advertisements Detection Using a Diverse Feature Set**

Source: [Mendeley Data – Dataset](https://doi.org/10.17632/5bzh52txpn.1)

The dataset contains 400 examples and 2,344 input features, with a category column used as the classification label.

The features include webpage element dimensions, URL-related attributes, and advertising-related indicators.

The dataset files are included in the datasets/ directory:

- `advert_data_set.data`
- `advert_data_set_names.csv`

No additional dataset download is required to run the project.

## Project Structure

```text
Advertisement_Detection_Project/
│
├── datasets/
│   ├── advert_data_set.data
│   └── advert_data_set_names.csv
│
├── src/
│   ├── main.py
│   ├── naive_bayes.py
│   └── rule_based.py
│
├── results/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Visual Studio Code

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd Advertisement_Detection_Project
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the dataset from the Mendeley Data link above and place the required files inside the `datasets/` folder.

### 5. Run the project

```bash
python src/main.py
```

## Experimental Setup

The dataset is divided into:

- 80% training data
- 20% testing data

Both approaches are evaluated using the same testing data.

The following metrics are used:

- Accuracy
- Precision
- Recall
- F1-score
- False Positive Rate

## Experimental Results

The following results were obtained during the initial evaluation:

Rule-Based Results: 
Accuracy: 76.25%
Precision: 72.22%
Recall: 90.70%
F1-score: 80.41%
False Positive Rate: 40.54%

Naive Bayes Results:
Accuracy: 83.75%
Precision: 81.25% 
Recall: 90.70%
F1-score: 85.71%
False Positive Rate: 24.32%

Naive Bayes achieved better overall results in this experiment in accuracy, precision, F1-score, and false positive rate.

These results are based on the current dataset and experimental setup.

## Limitations

- The dataset contains a relatively small number of examples compared to its number of features.
- The rule-based approach depends on predefined conditions.
- The results may differ when tested on other websites or datasets.
- Further testing with larger and more diverse datasets would be useful.

## Author

Kelowna Ngoyi

INSE 6180 – Data Mining

Concordia University

Fall 2026