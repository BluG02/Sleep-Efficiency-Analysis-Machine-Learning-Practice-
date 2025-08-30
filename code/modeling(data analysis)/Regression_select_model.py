import pandas as pd
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, RandomizedSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import randint

# 1. 데이터 로딩 및 목표 설정
df = pd.read_csv("D_S\\term_project\\ModelingSet.csv")
X = df.drop(columns=['Sleep efficiency'])
y = df['Sleep efficiency']

# 2. Train/Test 분할 및 스케일링
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. K-Fold 설정 (회귀에서는 Stratified가 아닌 일반 KFold 사용)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
results = []

# 4. 평가 함수 정의 (Test 및 CV)
def evaluate_test_reg(model, model_name, stage):
    model.fit(X_train_scaled, y_train)
    y_pred_test = model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred_test)
    r2 = r2_score(y_test, y_pred_test)
    results.append({
        'Stage': stage,
        'Model': model_name,
        'MSE': mse,
        'R²': r2
    })

def evaluate_cv_reg(model, model_name):
    # cross_val_predict을 이용해 train 데이터에서 예측값 산출
    y_pred_cv = cross_val_predict(model, X_train_scaled, y_train, cv=kf)
    mse = mean_squared_error(y_train, y_pred_cv)
    r2 = r2_score(y_train, y_pred_cv)
    results.append({
        'Stage': 'CV',
        'Model': model_name,
        'MSE': mse,
        'R²': r2
    })

# 5. 기본 회귀 모델 평가
evaluate_test_reg(LinearRegression(), "Linear Regression", "Test")
evaluate_cv_reg(LinearRegression(), "Linear Regression (CV)")

evaluate_test_reg(RandomForestRegressor(random_state=42), "Random Forest Regressor", "Test")
evaluate_cv_reg(RandomForestRegressor(random_state=42), "Random Forest Regressor (CV)")

evaluate_test_reg(GradientBoostingRegressor(random_state=42), "Gradient Boosting Regressor", "Test")
evaluate_cv_reg(GradientBoostingRegressor(random_state=42), "Gradient Boosting Regressor (CV)")

# 6. GridSearchCV 튜닝 및 평가 (RandomForestRegressor)
param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5]
}
grid = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid,
    cv=kf
)
grid.fit(X_train_scaled, y_train)
best_rf_grid = grid.best_estimator_

evaluate_test_reg(best_rf_grid, "Random Forest Regressor (GridSearch + CV)", "Test")

y_pred_cv_grid = cross_val_predict(best_rf_grid, X_train_scaled, y_train, cv=kf)
mse_cv_grid = mean_squared_error(y_train, y_pred_cv_grid)
r2_cv_grid = r2_score(y_train, y_pred_cv_grid)
results.append({
    'Stage': 'CV',
    'Model': "Random Forest Regressor (GridSearch + CV)",
    'MSE': mse_cv_grid,
    'R²': r2_cv_grid
})

# 7. RandomizedSearchCV 튜닝 및 평가 (RandomForestRegressor)
param_dist = {
    'n_estimators': randint(50, 200),
    'max_depth': [5, 10, 20, None],
    'min_samples_split': [2, 5, 10]
}
random_search = RandomizedSearchCV(
    RandomForestRegressor(random_state=42),
    param_distributions=param_dist,
    n_iter=20,
    cv=kf,
    random_state=42
)
random_search.fit(X_train_scaled, y_train)
best_rf_random = random_search.best_estimator_

evaluate_test_reg(best_rf_random, "Random Forest Regressor (RandomSearch + CV)", "Test")

y_pred_cv_random = cross_val_predict(best_rf_random, X_train_scaled, y_train, cv=kf)
mse_cv_random = mean_squared_error(y_train, y_pred_cv_random)
r2_cv_random = r2_score(y_train, y_pred_cv_random)
results.append({
    'Stage': 'CV',
    'Model': "Random Forest Regressor (RandomSearch + CV)",
    'MSE': mse_cv_random,
    'R²': r2_cv_random
})

# 8. 결과 출력
for r in results:
    print(f"\n=== {r['Model']} ({r['Stage']}) ===")
    print("MSE:", round(r['MSE'], 4))
    print("R²:", round(r['R²'], 4))
