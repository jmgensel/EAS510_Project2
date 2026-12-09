# Secondary-School Grade Prediction From Socioeconomic Factors
## Introduction
This project aims to predict at-risk students from socioeconomic and previous academic data, using the synthetic dataset found at https://www.kaggle.com/datasets/chaitanyajamble/grade-prediction-based-on-socioeconomic-factors.

Included models are:
- Naive Bayes Gaussian Classifier
- Adaboost for Decision Stump Forest
- Gradient Boosting for Decision Tree Forest
- Schapire's Original Boosting Algorithm for Decision Tree Forest
- Multilayer Feedforward Neural Network with Backpropagation 

Each model has modifiable hyperparameters towards the top of its .py file if you wish to experiment with them.

## Instructions
- Download the dataset from the Kaggle link above, extract the single csv file and place it in the main directory (same level as this README and main.py). Do NOT rename the csv file.
- In the project directory, run the command: ``` pip install -r requirements.txt```.
- After all requirements are installed, run the command ```python main.py``` or run the python script ```main.py``` in any way you wish that allows terminal input/output.
- Type a number 1-5 corresponding to the model you wish to run. A message should print fairly quickly to confirm that the model build phase has begun.
- Wait for the model to fully train and run predictions. Slower models may print progress updates.
- When the model has trained and predicted on test data, certain statistics will print to the terminal. You can then choose another model.
- To quit, type '6', 'q' or 'quit' when prompted for a model, and the script will terminate.
