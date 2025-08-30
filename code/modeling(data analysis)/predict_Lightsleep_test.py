# 1. 라이브러리 불러오기
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, GridSearchCV,RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

# 2. 데이터 불러오기 및 피처/타깃 분리
df = pd.read_csv("D_S\\term_project\\ModelingSet.csv")
X = df.drop(columns=['Sleep efficiency','REM sleep percentage','Light sleep percentage'])
y = df['Light sleep percentage']

# 3. 학습/테스트 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. StandardScaler 적용
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. GridSearchCV 파라미터 설정
param_rand = {
    'n_estimators': [50, 100, 150],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5, 10]
}

#  6. KFold 설정 + RandomizedSearchCV 실행
kf = KFold(n_splits=5, shuffle=True, random_state=42)
random_search = RandomizedSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_distributions=param_rand,
    n_iter=10,               # 디폴트 n_iter가 10이므로, 명시적으로 적어주거나 생략 가능
    cv=kf,
    scoring='r2',
    n_jobs=-1,
    random_state=42
)
random_search.fit(X_train_scaled, y_train)
best_rf = random_search.best_estimator_

# 7. 최적 모델 예측 및 평가
y_pred = best_rf.predict(X_test_scaled)
mse_test = mean_squared_error(y_test, y_pred)
r2_test = r2_score(y_test, y_pred)

# print("Best Parameters:", random_search.best_params_)
print("\n=== Random Forest Regressor (Light sleep) ===")
print("MSE (Test):", round(mse_test, 4))
print("R² (Test):", round(r2_test, 4))

