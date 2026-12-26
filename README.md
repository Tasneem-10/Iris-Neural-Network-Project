# Iris Neural Network Project

Explore how a neural network classifies Iris flowers from four measurements. The [notebook](Neural_Networks.ipynb) walks through the calculations in NumPy and trains a classifier in Keras. The [Streamlit app](app_iris.py) lets you change the inputs and training settings, inspect the calculations, and predict a flower's species.

## Run the app

Download and extract the repository, or clone it with Git. Open a terminal in the folder containing [requirements.txt](requirements.txt). The project was tested with Python 3.12.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app_iris.py
```

Open the local URL printed in the terminal. To explore the notebook separately, upload `Neural_Networks.ipynb` to [Google Colab](https://colab.research.google.com/) and run the cells in order.

## Explore the four tabs

1. **Forward Propagation** — Choose ReLU, sigmoid, or tanh. Change the input values and hidden layer sizes to inspect the weighted sums, activations, logits, and softmax probabilities. This demonstration uses fixed illustrative weights. Use the Classification tab for trained predictions.
2. **Learning Rate** — Compare one example's cross-entropy loss with the average cost over 105 training examples. Inspect a weight update and a numerical gradient check for one weight. Compare full-batch gradient descent at 0.001, 0.01, 0.1, and a rate of your choice over 100 iterations.
3. **Overfitting & Regularization** — Train on 15 examples and watch training and validation loss diverge. Compare the baseline with L1, L2, dropout, and weight decay. Adjust dropout and compare penalty strengths using the same initial weights and validation cross-entropy without penalties.
4. **Classification** — Train the Keras model, inspect training history and the test confusion matrix, then enter four measurements to predict a species.

## Dataset and preprocessing

Scikit-learn provides 150 samples across three species (*setosa*, *versicolor*, and *virginica*). No separate data download is required. Each sample contains sepal length, sepal width, petal length, and petal width in centimeters.

The stratified split assigns 105 samples to training, 22 to validation, and 23 to testing. The training set supplies the mean and standard deviation for scaling all three sets and new flowers.

## Recorded results

The default classifier uses two ReLU hidden layers with 16 and 8 units, L2 regularization of 0.001 on the first layer, 20% dropout after the second, and three softmax outputs. Adam minimizes sparse categorical cross-entropy with a batch size of 16. Early stopping monitors validation loss with a patience of 15 epochs and restores the best weights. The recorded run reached all 150 epochs.

| Test metric | Notebook result |
| --- | ---: |
| Accuracy | 95.65% |
| Loss | 0.1346 |
| Correct predictions | 22 of 23 |

Try the measurements `5.1, 3.5, 1.4, 0.2` in that order. The recorded classifier predicted **setosa**. Results can vary across environments and training settings.

In the separate NumPy experiment, validation loss reached its minimum at epoch 76 on the small training subset and then rose while training loss continued to fall. In the full training set comparison, the baseline achieved a validation loss of 0.489311, very close to L1 (0.489315) and L2 (0.489314). These results describe one split and one initialization.

<!-- Add the public Streamlit URL after deployment. -->
<!-- Add team names here if desired. -->
