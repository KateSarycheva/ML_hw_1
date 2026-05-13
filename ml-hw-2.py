import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Загрузка данных
df = pd.read_csv('AmesHousing.csv')
df_original = df.copy()

# 1. Очистка данных от пропусков
for col in ['Alley', 'Pool QC', 'Fence']:
    if col in df.columns:
        df[col] = df[col].fillna('None')

for col in ['Bsmt Full Bath', 'Garage Area']:
    if col in df.columns:
        df[col] = df[col].fillna(0)

if 'Lot Frontage' in df.columns:
    df['Lot Frontage'] = df.groupby('Neighborhood')['Lot Frontage'].transform(lambda x: x.fillna(x.median()))

# 2. One-Hot Encoding категориальных признаков
categorical_cols = df.select_dtypes(include=['object']).columns
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Заполняем оставшиеся NaN медианами
df = df.fillna(df.median())

# 3. Ridge регрессия и топ-10 признаков
X = df.drop('SalePrice', axis=1)
y = df['SalePrice']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

ridge = Ridge(alpha=1.0)
ridge.fit(X_scaled, y)

coefficients = pd.DataFrame({
    'feature': X.columns,
    'coef': ridge.coef_
})
top_10 = coefficients.reindex(coefficients.coef.abs().sort_values(ascending=False).index)[:10]

print("Топ-10 важных признаков для Ridge:")
print(top_10)

plt.figure(figsize=(10, 6))
plt.barh(top_10['feature'], top_10['coef'].abs())
plt.xlabel('|Coefficient|')
plt.title('Топ-10 признаков по модулю коэффициента (Ridge)')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# 4. Визуализация и поиск аномалий (цена vs площадь)
plt.figure(figsize=(12, 5))

# Метод 1: Z-score
z_scores = np.abs(stats.zscore(df_original[['Gr Liv Area', 'SalePrice']].dropna()))
outliers_z = (z_scores > 3).any(axis=1)

# Метод 2: IQR
Q1 = df_original['SalePrice'].quantile(0.25)
Q3 = df_original['SalePrice'].quantile(0.75)
IQR = Q3 - Q1
outliers_iqr = (df_original['SalePrice'] < (Q1 - 1.5 * IQR)) | (df_original['SalePrice'] > (Q3 + 1.5 * IQR))

# Метод 3: Isolation Forest
iso = IsolationForest(contamination=0.05, random_state=42)
outliers_if = iso.fit_predict(df_original[['Gr Liv Area', 'SalePrice']].dropna()) == -1

outliers = outliers_z | outliers_iqr | outliers_if

plt.subplot(1, 2, 1)
plt.scatter(df_original['Gr Liv Area'], df_original['SalePrice'], alpha=0.5, label='Норма')
plt.scatter(df_original.loc[outliers, 'Gr Liv Area'], 
           df_original.loc[outliers, 'SalePrice'], 
           color='red', alpha=0.7, label='Аномалии')
plt.xlabel('Жилая площадь (Gr Liv Area)')
plt.ylabel('Цена')
plt.title('До удаления аномалий')
plt.legend()

# Сравнение качества до и после
X_no_out = df_original[~outliers][['Gr Liv Area']]
y_no_out = df_original[~outliers]['SalePrice']
X_all = df_original[['Gr Liv Area']].dropna()
y_all = df_original['SalePrice'].loc[X_all.index]

model_before = Ridge(alpha=1.0)
scores_before = cross_val_score(model_before, X_all, y_all, cv=5, scoring='neg_mean_absolute_error')

model_after = Ridge(alpha=1.0)
scores_after = cross_val_score(model_after, X_no_out, y_no_out, cv=5, scoring='neg_mean_absolute_error')

print(f"\nMAE до удаления аномалий: {-scores_before.mean():.0f}")
print(f"MAE после удаления аномалий: {-scores_after.mean():.0f}")

plt.subplot(1, 2, 2)
plt.scatter(X_no_out, y_no_out, alpha=0.5, color='green', label='После очистки')
plt.xlabel('Жилая площадь (Gr Liv Area)')
plt.ylabel('Цена')
plt.title('После удаления аномалий')
plt.legend()
plt.tight_layout()
plt.show()

# 5. Сегментация без цены
from sklearn.cluster import KMeans

seg_features = ['Gr Liv Area', 'Overall Qual', 'Year Built', 'Total Bsmt SF', 'Garage Area']
X_seg = df[seg_features].fillna(df[seg_features].median())
scaler_seg = StandardScaler()
X_seg_scaled = scaler_seg.fit_transform(X_seg)

kmeans = KMeans(n_clusters=5, random_state=42)
df_original['Segment'] = kmeans.fit_predict(X_seg_scaled)

print("\nСегментация (средние значения признаков по кластерам):")
print(df_original.groupby('Segment')[seg_features].mean().round(1))

# 6. PCA + регрессия
num_cols = df.select_dtypes(include=[np.number]).columns.drop('SalePrice')
X_num = df[num_cols].fillna(df[num_cols].median())
X_num_scaled = scaler.fit_transform(X_num)

pca = PCA(n_components=0.95)  # 95% дисперсии
X_pca = pca.fit_transform(X_num_scaled)

print(f"\nPCA: {X_num.shape[1]} признаков → {X_pca.shape[1]} компонент")

X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)
ridge_pca = Ridge(alpha=1.0)
ridge_pca.fit(X_train, y_train)
y_pred = ridge_pca.predict(X_test)
print(f"MAE на PCA-компонентах: {mean_absolute_error(y_test, y_pred):.0f}")

# 7. Анализ динамики цен
df_original['Sale_Date'] = pd.to_datetime(df_original['Yr Sold'].astype(str) + '-' + 
                                          df_original['Mo Sold'].astype(str) + '-01')

# Цены по годам
yearly_prices = df_original.groupby('Yr Sold')['SalePrice'].median()
print("\nМедианные цены по годам:")
print(yearly_prices)

# Цены по месяцам
monthly_prices = df_original.groupby('Mo Sold')['SalePrice'].median()
print("\nМедианные цены по месяцам:")
print(monthly_prices)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
yearly_prices.plot(kind='bar', color='steelblue')
plt.title('Медианная цена по годам')
plt.ylabel('Цена')
plt.axvline(x=2, color='red', linestyle='--', alpha=0.5)  # 2008

plt.subplot(1, 2, 2)
monthly_prices.plot(kind='bar', color='coral')
plt.title('Медианная цена по месяцам')
plt.ylabel('Цена')
plt.tight_layout()
plt.show()

# Сезонность: весна vs зима
spring = df_original[df_original['Mo Sold'].isin([3,4,5])]['SalePrice'].median()
winter = df_original[df_original['Mo Sold'].isin([12,1,2])]['SalePrice'].median()
print(f"\nМедианная цена весной: {spring:.0f}")
print(f"Медианная цена зимой: {winter:.0f}")
print(f"Разница: {spring - winter:.0f} ({(spring/winter - 1)*100:.1f}%)")

# Признаки возраста и ремонта
df_original['House_Age'] = df_original['Yr Sold'] - df_original['Year Built']
df_original['Years_Since_Remodel'] = df_original['Yr Sold'] - df_original['Year Remod/Add']

print(f"\nСредний возраст дома при продаже: {df_original['House_Age'].mean():.0f} лет")
print(f"Средний срок с последнего ремонта: {df_original['Years_Since_Remodel'].mean():.0f} лет")

# Проверка кризиса 2008
before_2008 = df_original[df_original['Yr Sold'] < 2008]['SalePrice'].median()
after_2008 = df_original[df_original['Yr Sold'] >= 2008]['SalePrice'].median()
print(f"\nМедианная цена до 2008: {before_2008:.0f}")
print(f"Медианная цена с 2008: {after_2008:.0f}")
print(f"Изменение: {((after_2008/before_2008) - 1)*100:.1f}%")