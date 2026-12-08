# Final Report

## Abstract - 150–250 words. Summarize the question, data, approach, main numerical findings, conclusion, and any major qualifying limitation.


## Introduction - State the problem, motivation, scope, and precise question.
Student academic performance is influenced by a combination of academic, behavioral, demographic, and socioeconomic factors.
However, the effect of these factors is often uncertain, inconsistent or otherwise difficult to substantiate directly and with explicit equations.
Identifying students who may be at risk of poor academic outcomes can help educators recognize potential difficulties earlier and provide appropriate academic support.
Additional challenges in identification occur because the factors associated with academic risk may interact in complex ways,
they do not affect students equally, and students classified as at risk are only a small proportion of the overall student population.
Also hindering identification is the fact that not all of this data is necessarily available for all students.

The problem addressed in this project is the classification of students into two categories: at risk and not at risk.
It uses student attributes to train and evaluate several machine learning classifiers.
The primary motivation is to investigate whether these models can identify at-risk students while limiting false-positive predictions.
This distinction is important because a model that identifies nearly every student as not at risk may achieve high overall accuracy while failing to identify the students who need assistance.
Therefore, overall accuracy is not measured throughout this project and report, instead focusing on model precision and recall.

The scope of the project includes data preprocessing, feature selection, model implementation, and performance evaluation.
Four classification approaches are considered: Gaussian Naive Bayes, AdaBoost, Gradient Boosting, and Schapire's Boosting Algorithm.
This project largely implements these models from scratch rather than using pre-existing libraries,
providing an opportunity to examine how the algorithms operate, how they handle imbalanced data, and how their predictions differ.

The central research question is:
```
How effectively can custom implementations of Gaussian Naive Bayes, AdaBoost, Gradient Boosting, and Schapire Boosting identify at-risk students from academic and socioeconomic characteristics?
```
The project also investigates whether preprocessing decisions, class balancing techniques, and model configurations improve the identification of at-risk students.

## Background / Related Work
### Student Risk Classification
Student performance prediction is a classification problem in which available student characteristics are used to estimate an outcome such as academic success, failure, or at-risk status.
This project only considers student outcomes as "at-risk" or not at-risk.
Potentially useful predictors include previous academic performance, attendance, study habits, educational background, and socioeconomic characteristics including
residence type, school type, family income and parental education and occupation.

These variables likely vary in their usefulness towards outcome prediction.
Previous grades, attendance, and study time have fairly direct influence or provide fairly direct insight on a student's performance.
On the other hand, demographic and socioeconomic factors provide indirect context about a student, which may or may not be important for performance prediction.
The relationships between these variables may also provide insight where each individual variable did not.

Machine learning classification offers a way to investigate these relationships and identify patterns that may not be captured through simple rules.
My contribution to this problem is specifically applying several existing models to the classification problem of predicting student grades.

### Gaussian Naive Bayes
Gaussian Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem that estimates the probability of an observation belonging to a particular class given its feature values.

The algorithm assumes that features are conditionally independent given the class, which can greatly impact performance if features are not independent.
The classifier estimates a class-specific mean and standard deviation for each feature from the training data.
Then, for each testing example, the classifier uses those estimates to calculate prediction confidence for each class,
and chooses the class with the highest confidence value (optionally with a bias value given to certain classes).

### Boosting Algorithms
Boosting is a machine learning approach that uses ensemble voting from many weak classifiers to come to a consensus on an example's class.

Adaboost sequentially trains many very weak learners known as "decision stumps", which make their decision on only one feature.
After each stump is trained, training examples that are misclassified are given additional emphasis when training later stumps, so that each stump tries to make up for the mistakes of earlier-trained stumps.
Additionally, each stump is given voting weight corresponding to its performance on the training examples.
Finally, predictions are made based on a weighted vote from all stumps.

Gradient Boosting also uses sequential training, but with full decision trees that branch to consider multiple features before making a prediction.
When training a new tree, the algorithm attempts to fit it to the residual errors of the existing forest (i.e. the group of decision trees).
In short, each additional tree attempts to improve the forest's predictions by counteracting previous trees' errors.
A popular function for final estimations from Gradient Boosting is the sigmoid function, which this project also uses.

Schapire boosting trains three ensembles of trees:
- C1 is built normally on the full set of training data.
- C2 is built using a subset of the training data that scores roughly 50% on C1.
- C3 is built using the subset of training data that C1 and C2 disagree on.

Each ensemble holds a vote on each testing example;
if C1 and C2 both come to the same classification with their vote, then that consensus is used for the example's final prediction;
if they disagree, then C3's vote determines the example's prediction.
Some implementations replace C3 with another recursive set of ensembles (training a new C1 on the disagreed-upon examples and a new C2 and C3 accordingly),
but this project does not.

### Class Imbalance
A major challenge in student risk classification (and many other classification problems) is class imbalance.
If relatively few students are classified as at risk, a classifier can achieve high accuracy by predicting the majority class for almost every observation.
For this reason, accuracy alone is insufficient.

The project evaluates models using:
- Precision: The proportion of students predicted as at risk who actually belong to the at-risk class.
- Recall: The proportion of actual at-risk students correctly identified.
- Confusion matrix: The counts of true positives, true negatives, false positives, and false negatives.

There are some methods in data preprocessing that can help to counteract class imbalance.
This project explores the effectiveness of two of these methods, oversampling and stratified splitting, for their use in this particular problem.

## Data
The project uses the dataset "Grade prediction based on socioeconomic factors",
which is a synthetic dataset containing student-level observations and attributes intended to support the prediction of academic risk.
Each observation represents an individual student, and the target variable is at_risk_flag, a binary indicator identifying whether the student is considered at risk.

The dataset contains approximately 12,000 observations.
The target classes are highly imbalanced, with at-risk students representing approximately 2% of the records.
This imbalance is an important characteristic of the dataset because a classifier can achieve high accuracy by predicting the majority class while failing to identify students who are actually at risk.

### Features
Some features in the dataset were ignored as they were irrelevant, identifying, redundant, or not meant to be known at time of prediction:
- student_id
- academic_year
- survey_date
- family_income_bracket
- final_grade_pct
- grade_class

The target feature is "at_risk_flag", which is a 1 if a student is considered "at-risk" and 0 otherwise.
A student is considered at-risk if their final grade is below 40%.

The features that were considered by the models are:
- age
- gender (M, F, Other)
- grade_level
- school_type (government, government-aided, private-unaided)
- residence_type (urban, semi-urban, rural)
- family_size
- num_siblings
- single_parent_household (boolean)
- annual_family_income_inr
- parental_education_level (no formal, primary, secondary, higher secondary, bachelor's degree, master's degree, doctorate)
- parental_occupation (unemployed, skilled labor/trade, professional, clerical/service, business/self-employed, managerial/executive, unskilled labor)
- has_internet_access (boolean)
- has_computer_or_laptop (boolean)
- distance_to_school_km
- scholarship_status (none, partial, full)
- attendance_rate_pct
- previous_year_grade_pct

Note that the features listed above that begin with "parental_" are actually each two features beginning with "mother_" and "father_".
Booleans are labeled, and features that can be one of many string values have their possible values listed after them.
Other features are numerical (integer or float).

### Limitations
The most obvious limitation of the dataset and the most glaring difficulty throughout this project is the large class imbalance.
There are 12,000 total records in the dataset, 11,806 of which are not at-risk.
That leaves roughly 1.6% of students to be considered at-risk.
This is realistic since in reality, the students who are scoring under 40% in their classes are a vast minority of a student population.
The methods used to attempt to combat this class imbalance is discussed numerous times elsewhere in this report.

Secondly, roughly 2-6% of the data is intentionally missing-at-random, simulating the realities of incomplete data in the real world.
Not all surveys will have perfect responses, with some fields being left blank or not fitting any pre-defined category.
This problem would be especially prevalant in a real-world application of this model, which would presumably require all students of a school to share this data to predict at-risk status.
The method used to handle this problem is discussed in the methodology section.

Finally, a small share of outliers are included in the data.
Roughly 0.3% of students are from extreme high-income households or have extreme study-hour values.
Additionally, roughly 2% of students are edge cases for having high socioeconomic status while underperforming, or vice versa.
This introduces additional difficulty in prediction, and I suspect it has caused many issues in training.

## Methodology - Justify baseline, comparison, preprocessing, splitting/validation, metrics, configurations, and leakage safeguards.
### Overview
Of the four models used for this project, the Gaussian Naive Bayes classifier is considered the baseline.
While it utilizes the training data to attempt to predict at-risk status, it treats features independently, 
so it can be considered a simple alternative to other models that is expected to fail in many areas without being too incompetent.

The other models - Adaboost, Gradient Boosting, and Schapire Boosting - are evaluated against Naive Bayes to determine if there is meaningful improvement.
The metrics used for comparison are Precision and Recall.
Precision is the percentage of at-risk flags that the model predicted that were correct.
Recall is the percentage of actual at-risk students that the model actually flagged.
These metrics are the most useful for evaluation because they address the two main concerns an at-risk flagging system could raise.
Recall is measured to ensure that the model is able to identify most at-risk students, which is the actual goal of the system in its hypothetical implementation.
Precision is measured to ensure that the flags the system raises are actually useful; with a high number of false positives, flags would be nearly meaningless.

### Data Processing
After reading the data, the first step taken in preprocessing is to convert strings to numerical values that every model can use.
A few strings were able to be processed directly into numeric data.
The best example for this is scholarship; no scholarship was converted to 0, partial was converted to 1, and full was converted to 2.
Similarly, parental education level followed a clear hierarchy and was able to be converted into a single integer within each row.
However, most strings were converted via one-hot encoding, creating several new columns filled with 0 and a single 1 indicating which of the strings was actually present.
So, for example, the gender feature was converted into three features, gender_male, gender_female and gender_other.
A male student would have a 1 for feature gender_male and 0 for both gender_female and gender_other.

Following string conversion, the data is split randomly between training and testing data.
Splitting is done at this point to avoid data leakage during normalization as testing normalization should not be based on data from training standardization.
The current implementation uses a seed for this split, which you can change by editing line 21 of main.py.

During some iterations of this program, a stratified split was used, ensuring an equivalent ratio of at-risk students in the training and testing data.
This had a negligible effect, so it is no longer implemented, although it still exists in comment form in main.py.
I suspect that an uneven split was not the problem, at least with my chosen random seed, which is why it had little effect on precision and recall.

Following the split, the training and testing data was normalized separately via IQR Standardization (aka Robust Scaling).
For each instance of a feature, IQRS subtracts the feature's median before dividing it by the interquartile range of the feature.
This standardization metric was chosen due to the outliers that appear in the dataset.
IQRS is particularly adept at keeping outliers intact without allowing them to distort the other values in the dataset
(for example, by pushing every other value extremely close together).

During some iterations of this program, the training data would be oversampled following normalization.
This does not occur in my final submission of this project as I found it had negligible to negative effect on precision and recall, 
though the code still exists in comment form in main.py, and the oversample function still exists in helpers.py.
Oversampling simply duplicated some records that had positive at-risk flags before reshuffling them into the training data.

## Results


## Discussion - Answer the question using evidence...


## Conclusion


## References
Source for the dataset used in this project:
- https://www.kaggle.com/datasets/chaitanyajamble/grade-prediction-based-on-socioeconomic-factors

Source on Naive Bayes and its limitations:
- Rish, I. (2001). An empirical study of the naive Bayes classifier. In IJCAI 2001 Workshop on Empirical Methods in Artificial Intelligence.

Source on Adaboost:
- Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. Journal of Computer and System Sciences, 55(1), 119–139. https://doi.org/10.1006/jcss.1997.1504

Source on Gradient Boosting:
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. The Annals of Statistics, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451

Source discussing class imbalance:
- He, H., & Garcia, E. A. (2009). Learning from imbalanced data. IEEE Transactions on Knowledge and Data Engineering, 21(9), 1263–1284. https://doi.org/10.1109/TKDE.2008.239

## Contributions and AI Assistance
This was a solo project. All work, unless partially attributed to AI, is done by me.

AI contributions are noted across code with a comment beginning with "AI Disclosure: [details]". Here are the disclosures, listed: