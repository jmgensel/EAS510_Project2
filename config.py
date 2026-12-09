DATA_FILE = "data/student_grade_ses_dataset.csv"    # Filepath to csv of raw data
DATA_SIZE = 10000                                   # Total number of records to use, split between training and testing.
DATA_SIZE_FULL = True                               # Boolean; if true, above value is ignored and full dataset is used.
TEST_RATIO = 0.20                                   # Percentage of records to be put into testing. 0.2 is 20%.
SEED = 99                                           # Train/Test split seed.