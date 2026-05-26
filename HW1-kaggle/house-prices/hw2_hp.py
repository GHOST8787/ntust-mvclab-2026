import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 載入資料
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

# 看一下資料長什麼樣
print("Train 資料大小:", train.shape)
print("Test 資料大小:", test.shape)
print(train.head())

# 看看有沒有缺失值
missing = train.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print("\n缺失值最多的欄位：")
print(missing.head(10))

# 看看房價分布
plt.figure(figsize=(8, 4))
plt.hist(train['SalePrice'], bins=50, color='steelblue')
plt.title('Sale Price Distribution')
plt.xlabel('SalePrice')
plt.ylabel('Count')
plt.savefig('price_distribution.png')
print("圖片已存成 price_distribution.png")

# 對房價做 Log 轉換
train['SalePrice_log'] = np.log1p(train['SalePrice'])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.hist(train['SalePrice'], bins=50, color='steelblue')
ax1.set_title('Original SalePrice')
ax2.hist(train['SalePrice_log'], bins=50, color='orange')
ax2.set_title('Log SalePrice')
plt.savefig('price_log.png')
print("圖片已存成 price_log.png")

# 合併 train 和 test 一起處理（方便統一前處理）
all_data = pd.concat([train.drop(['SalePrice', 'SalePrice_log'], axis=1), test])
all_data = all_data.reset_index(drop=True)
print("合併後大小:", all_data.shape)

# 缺失值處理
# 文字欄位：填 'None'（代表沒有這個設施）
cols_fill_none = ['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu',
                  'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
                  'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
                  'MasVnrType']
for col in cols_fill_none:
    all_data[col] = all_data[col].fillna('None')

# 數字欄位：填 0
cols_fill_zero = ['GarageYrBlt', 'GarageArea', 'GarageCars',
                  'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
                  'BsmtFullBath', 'BsmtHalfBath', 'MasVnrArea']
for col in cols_fill_zero:
    all_data[col] = all_data[col].fillna(0)

# LotFrontage：用同區域的中位數填
all_data['LotFrontage'] = all_data.groupby('Neighborhood')['LotFrontage'].transform(
    lambda x: x.fillna(x.median()))

# 其他剩餘缺失值填眾數
all_data = all_data.fillna(all_data.mode().iloc[0])

print("處理後缺失值總數:", all_data.isnull().sum().sum())

# 把文字欄位轉成數字（One-Hot Encoding）
all_data = pd.get_dummies(all_data)
print("One-Hot Encoding 後欄位數:", all_data.shape[1])

# 把 train 和 test 分回來
X_train = all_data[:len(train)]
X_test = all_data[len(train):]

# 目標值（用 log 轉換後的房價）
y_train = train['SalePrice_log']

print("X_train 大小:", X_train.shape)
print("X_test 大小:", X_test.shape)

from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_score

# 模型一：Ridge Regression（Linear Regression 的加強版）
ridge = Ridge(alpha=10)

# 模型二：Gradient Boosting（強力的樹狀模型）
gbr = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, 
                                 max_depth=4, random_state=42)

# 用交叉驗證評估模型（不需要自己切 train/test）
ridge_score = cross_val_score(ridge, X_train, y_train, cv=5, scoring='neg_mean_squared_error')
gbr_score = cross_val_score(gbr, X_train, y_train, cv=5, scoring='neg_mean_squared_error')

print(f"Ridge RMSE: {np.sqrt(-ridge_score.mean()):.4f}")
print(f"GBR RMSE:   {np.sqrt(-gbr_score.mean()):.4f}")

# 訓練兩個模型
ridge.fit(X_train, y_train)
gbr.fit(X_train, y_train)

# 預測（取兩個模型的平均）
pred_ridge = ridge.predict(X_test)
pred_gbr = gbr.predict(X_test)
pred_final = (pred_ridge + pred_gbr) / 2

# 轉回原始房價（因為我們訓練時用 log，所以要 expm1 還原）
pred_final = np.expm1(pred_final)

# 產生繳交檔案
submission = pd.read_csv('data/sample_submission.csv')
submission['SalePrice'] = pred_final
submission.to_csv('hw2_sample_submission.csv', index=False)
print("完成！已存成 hw2_sample_submission.csv")
print(submission.head())

# 畫 Loss 曲線圖
train_sizes = [100, 300, 500, 700, 900, 1100, 1300, 1460]
train_errors = []
val_errors = []

for size in train_sizes:
    gbr_temp = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                          max_depth=4, random_state=42)
    gbr_temp.fit(X_train[:size], y_train[:size])
    
    train_pred = gbr_temp.predict(X_train[:size])
    val_pred = gbr_temp.predict(X_train[size:] if size < 1460 else X_train)
    
    train_errors.append(np.sqrt(np.mean((train_pred - y_train[:size])**2)))
    val_errors.append(np.sqrt(np.mean((val_pred - y_train[size:])**2)) if size < 1460 else train_errors[-1])

plt.figure(figsize=(8, 4))
plt.plot(train_sizes, train_errors, label='Train Error', color='steelblue')
plt.plot(train_sizes, val_errors, label='Val Error', color='orange')
plt.xlabel('Training Size')
plt.ylabel('RMSE')
plt.title('Learning Curve')
plt.legend()
plt.savefig('learning_curve.png')
print("已存成 learning_curve.png")