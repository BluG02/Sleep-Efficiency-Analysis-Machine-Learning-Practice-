import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, RandomizedSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, confusion_matrix
from scipy.stats import randint

# 1. 데이터 로딩 및 라벨 생성
df = pd.read_csv("D_S\\term_project\ModelingSet.csv")
df['Sleep_Label'] = (df['Sleep efficiency'] >= 0.85).astype(int)
print(df['Sleep efficiency'].mean())
# 2. Feature 설정 (REM, Light 제외)
X = df.drop(columns=['Sleep efficiency', 'Sleep_Label'])
y = df['Sleep_Label']

# 3. Train/Test 분할 및 스케일링
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Stratified K-Fold 설정
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []

# 5. 평가 함수 정의
def evaluate_test(model, model_name, stage):
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    results.append({
        'Stage': stage,
        'Model': model_name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'MSE': mean_squared_error(y_test, y_proba),
        'R²': r2_score(y_test, y_proba),
        'Confusion Matrix': confusion_matrix(y_test, y_pred)
    })

def evaluate_cv(model, model_name):
    y_proba = cross_val_predict(model, X_train_scaled, y_train, cv=skf, method="predict_proba")[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)
    results.append({
        'Stage': 'CV',
        'Model': model_name,
        'Accuracy': accuracy_score(y_train, y_pred),
        'MSE': mean_squared_error(y_train, y_proba),
        'R²': r2_score(y_train, y_proba),
        'Confusion Matrix': confusion_matrix(y_train, y_pred)
    })

# 6. 기본 모델 평가
evaluate_test(LogisticRegression(max_iter=1000, random_state=42), "Logistic Regression", "Test")
evaluate_cv(LogisticRegression(max_iter=1000, random_state=42), "Logistic Regression (CV)")

evaluate_test(DecisionTreeClassifier(random_state=42), "Decision Tree", "Test")
evaluate_cv(DecisionTreeClassifier(random_state=42), "Decision Tree (CV)")

evaluate_test(RandomForestClassifier(random_state=42), "Random Forest", "Test")
evaluate_cv(RandomForestClassifier(random_state=42), "Random Forest (CV)")

# 7. GridSearchCV 튜닝 및 평가
param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5]
}
grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=skf)
grid.fit(X_train_scaled, y_train)
best_rf_grid = grid.best_estimator_

evaluate_test(best_rf_grid, "Random Forest (GridSearch + CV)", "Test")

y_proba_cv_grid = cross_val_predict(best_rf_grid, X_train_scaled, y_train, cv=skf, method="predict_proba")[:, 1]
y_pred_cv_grid = (y_proba_cv_grid >= 0.5).astype(int)
results.append({
    'Stage': 'CV',
    'Model': 'Random Forest (GridSearch + CV)',
    'Accuracy': accuracy_score(y_train, y_pred_cv_grid),
    'MSE': mean_squared_error(y_train, y_proba_cv_grid),
    'R²': r2_score(y_train, y_proba_cv_grid),
    'Confusion Matrix': confusion_matrix(y_train, y_pred_cv_grid)
})

# 8. RandomizedSearchCV 튜닝 및 평가
param_dist = {
    'n_estimators': randint(50, 200),
    'max_depth': [5, 10, 20, None],
    'min_samples_split': [2, 5, 10]
}
random_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions=param_dist,
    n_iter=20,
    cv=skf,
    random_state=42
)
random_search.fit(X_train_scaled, y_train)
best_rf_random = random_search.best_estimator_

evaluate_test(best_rf_random, "Random Forest (RandomSearch + CV)", "Test")

y_proba_cv_random = cross_val_predict(best_rf_random, X_train_scaled, y_train, cv=skf, method="predict_proba")[:, 1]
y_pred_cv_random = (y_proba_cv_random >= 0.5).astype(int)
results.append({
    'Stage': 'CV',
    'Model': 'Random Forest (RandomSearch + CV)',
    'Accuracy': accuracy_score(y_train, y_pred_cv_random),
    'MSE': mean_squared_error(y_train, y_proba_cv_random),
    'R²': r2_score(y_train, y_proba_cv_random),
    'Confusion Matrix': confusion_matrix(y_train, y_pred_cv_random)
})

# 9. 결과 출력
for r in results:
    print(f"\n=== {r['Model']} ({r['Stage']}) ===")
    print("Confusion Matrix:\n", r['Confusion Matrix'])
    print("Accuracy:", round(r['Accuracy'], 4))
    print("MSE:", round(r['MSE'], 4))
    print("R²:", round(r['R²'], 4))
