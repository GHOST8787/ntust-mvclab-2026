import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 載入資料
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

print("Train 大小:", train.shape)
print("Test 大小:", test.shape)
print(train.head())
print("\n存活率:", train['Survived'].mean())

# 看缺失值
missing = train.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print("\n缺失值：")
print(missing)

# 看各欄位
print("\n欄位說明：")
print(train.dtypes)

print("\n缺失值：")
print(train.isnull().sum())

# 合併處理
all_data = pd.concat([train.drop('Survived', axis=1), test])
all_data = all_data.reset_index(drop=True)

# 前處理
all_data['Age'] = all_data['Age'].fillna(all_data['Age'].median())
all_data['Fare'] = all_data['Fare'].fillna(all_data['Fare'].median())
all_data['Embarked'] = all_data['Embarked'].fillna(all_data['Embarked'].mode()[0])
all_data = all_data.drop(['Cabin', 'Ticket', 'Name', 'PassengerId'], axis=1)

# 文字轉數字
all_data = pd.get_dummies(all_data)

# 分回 train / test
X_train = all_data[:len(train)]
X_test = all_data[len(train):]
y_train = train['Survived']

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

# 建模型
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

model = RandomForestClassifier(n_estimators=100, random_state=42)
scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
print(f"交叉驗證 Accuracy: {scores.mean():.4f}")

# 訓練並預測
model.fit(X_train, y_train)
pred = model.predict(X_test)

# 產生繳交檔案
submission = pd.read_csv('gender_submission.csv')
submission['Survived'] = pred
submission.to_csv('hw2_gender_submission.csv', index=False)
print("完成！已存成 hw2_gender_submission.csv")