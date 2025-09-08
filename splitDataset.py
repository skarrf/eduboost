import pandas as pd
from sklearn.model_selection import train_test_split

dataset = pd.read_csv('clean.csv')

clean_train, clean_test = train_test_split(dataset, test_size=0.2, random_state=42)

clean_train.to_csv('clean_train.csv', index=False)
clean_test.to_csv('clean_test.csv', index=False)

print(f"Train rows: {len(clean_train)}")
print(f"Test rows: {len(clean_test)}")
