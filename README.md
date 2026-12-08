# 🚗 AutoPredict – Automobile Performance Prediction

## 📌 Overview

AutoPredict is a Machine Learning-based web application that predicts automobile performance using a Decision Tree Regression algorithm. It takes vehicle specifications as input and generates predictions through an interactive and user-friendly Streamlit interface.

The project demonstrates how Machine Learning can be used to analyze automobile-related data and estimate performance based on different vehicle parameters.

## 🎯 Features

- Predict automobile performance using Decision Tree Regression.
- Accepts six vehicle parameters as input.
- Interactive web interface developed using Streamlit.
- Displays predicted results instantly.
- Provides a summary of entered vehicle specifications.
- Visualizes the trained Decision Tree structure.
- Professional and responsive dashboard design.

## 📊 Dataset Information

The project uses an automobile performance dataset containing 1,000 records and the following features:

| Feature | Description |
|---|---|
| Engine_CC | Engine capacity |
| Horsepower | Engine horsepower |
| Vehicle_Weight | Vehicle weight |
| Cylinders | Number of cylinders |
| Aerodynamic_Drag | Aerodynamic drag value |
| Transmission_Gears | Number of transmission gears |

**Target Variable:** The prediction target depends on the column selected during model training.

## 🤖 Machine Learning Algorithm

**Decision Tree Regression**

Decision Tree Regression is a supervised machine learning algorithm that learns decision rules from training data to predict continuous numerical values.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Pickle

## 📁 Project Structure

```text
AutoPredict/
│
├── app.py
├── finalized_model_Decision_Tree.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone git clone https://github.com/vaishnavi1607-byte/Automobile_Predict.git
```

### 2. Navigate to the project folder

```bash
cd AutoPredict
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

### 5. Open in
