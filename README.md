# Iris-Neural-Network-Project
### Interactive Neural Network Learning and Classification System

## 📌 Project Overview

This project demonstrates the complete workflow of Neural Networks, starting from Forward Propagation and Backpropagation to Regularization and Classification.

It combines a Google Colab notebook for implementing and understanding neural network concepts with an interactive Streamlit web application that allows users to experiment with different network configurations and observe their effects.

The project uses the **Iris Dataset** to classify flowers into three species:
- Setosa
- Versicolor
- Virginica

## 🎯 Project Objectives

- Understand and implement Forward Propagation.
- Calculate Loss and Cost functions.
- Implement Backpropagation and Gradient Descent.
- Verify gradients using Numerical Gradient Checking.
- Compare different Learning Rates.
- Demonstrate Overfitting.
- Apply Regularization techniques.
- Build and evaluate a neural network classifier.
- Provide an interactive interface for experimenting with neural networks.

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- TensorFlow / Keras
- Streamlit
- Google Colab

## 📂 Project Structure

```text
Neural-Networks-Project/
│
├── Neural_Networks.ipynb
│   └── Google Colab notebook containing implementations,
│       experiments, training, and evaluation.
│
├── app.py
│   └── Interactive Streamlit application.
│
├── requirements.txt
│   └── Required Python libraries.
│
└── README.md
    └── Project documentation.
```

## 📓 Google Colab Notebook

The notebook covers the theoretical and practical implementation of neural networks.

### 1. Data Preparation
- Load the Iris dataset.
- Separate input features and target labels.
- Split the dataset into training, validation, and testing sets.
- Apply feature scaling using StandardScaler.

### 2. Activation Functions
Implementation of:
- ReLU
- Sigmoid
- Tanh
- Softmax

### 3. Forward Propagation
Implement a neural network with:
- 4 input features.
- Two hidden layers.
- 3 output neurons.

Display the weighted inputs and activated outputs of each layer.

### 4. Loss and Cost Functions
Implement Cross-Entropy Loss to measure prediction errors.

### 5. Backpropagation
- Calculate gradients manually.
- Update weights and biases.
- Apply Gradient Descent.

### 6. Numerical Gradient Checking
Compare analytical gradients with numerical gradients to verify the correctness of Backpropagation.

### 7. Learning Rate Comparison
Compare different learning rates and observe their effects on training cost.

### 8. Overfitting Demonstration
Train a network using a small training subset and compare training loss with validation loss to demonstrate overfitting.

### 9. Regularization Techniques
Experiment with:
- L1 Regularization
- L2 Regularization
- Dropout
- Weight Decay

### 10. Classification
Build and train a Keras neural network classifier using:
- Two hidden layers.
- Early Stopping.
- Training and validation monitoring.
- Test evaluation.
- Confusion Matrix.
- New flower prediction.

## 🌐 Streamlit Interactive Application

The application provides four main sections:

### 1. Forward Propagation
- Select an activation function.
- Change the number of inputs.
- Adjust the number of neurons in hidden layers.
- Enter input values.
- View weighted inputs and activated outputs for each layer.

### 2. Learning Rate Comparison
- Experiment with different learning rates.
- Observe how learning rates affect training cost.
- Compare convergence behavior.

### 3. Overfitting & Regularization
- Run an overfitting demonstration.
- Compare training and validation loss.
- Experiment with L1 and L2 regularization.
- Adjust penalty strength and dropout rate.
- Compare different regularization methods.

### 4. Classification
- Configure the neural network.
- Train and evaluate the classifier.
- View training and validation curves.
- Display the confusion matrix.
- Enter new flower measurements and predict the flower species.

## 📊 Dataset

The project uses the Iris dataset from Scikit-learn.

| Dataset Information | Value |
|---|---:|
| Total Samples | 150 |
| Input Features | 4 |
| Output Classes | 3 |
| Training Samples | 105 |
| Validation Samples | 22 |
| Testing Samples | 23 |

## 📈 Example Results

One of the recorded classification experiments achieved:

| Metric | Result |
|---|---:|
| Test Accuracy | 95.65% |
| Test Loss | 0.1756 |
| Test Samples | 23 |
| Correct Predictions | 22 |

Results may vary depending on training settings and model initialization.

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd Neural-Networks-Project
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## ☁️ Google Colab

Open `Neural_Networks.ipynb` using Google Colab to run the notebook experiments.

## 👥 Team Members

**Project:** Neural Networks

Add your team members' names and student IDs here.

## 📌 Conclusion

This project provides both a practical implementation and an interactive learning environment for understanding neural networks.

It demonstrates how neural networks process input data, learn through Backpropagation, reduce overfitting using regularization techniques, and perform classification tasks.

The combination of Google Colab and Streamlit makes it possible to explore neural network concepts through both code implementation and interactive experimentation.
