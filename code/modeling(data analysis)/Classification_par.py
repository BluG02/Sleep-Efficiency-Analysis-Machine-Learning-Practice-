# 1. 라이브러리 불러오기
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, confusion_matrix
from sklearn.tree import plot_tree
from scipy.stats import randint
import matplotlib.pyplot as plt

# 2. 데이터 불러오기 및 Sleep_Label 생성
df = pd.read_csv("D_S\\term_project\ModelingSet.csv")
df['Sleep_Label'] = (df['Sleep efficiency'] >= 0.85).astype(int)

# 3. Feature / Target 분리 (모든 feature 사용)
X = df.drop(columns=['Sleep efficiency', 'Sleep_Label'])
y = df['Sleep_Label']

# 4. 학습/테스트 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 5. StandardScaler 적용
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. RandomizedSearchCV 파라미터 설정
param_dist = {
    'n_estimators': randint(50, 150),
    'max_depth': [3, 5, 10, None],
    'min_samples_split': [2, 5, 10]
}


# 7. StratifiedKFold 설정 + RandomizedSearchCV 실행
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
random_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_distributions=param_dist,
    n_iter=20,
    scoring='accuracy',
    cv=skf,
    random_state=42
)
random_search.fit(X_train_scaled, y_train)
best_rf = random_search.best_estimator_

# 8. 최적 모델 예측 및 평가
y_pred = best_rf.predict(X_test_scaled)
y_proba = best_rf.predict_proba(X_test_scaled)[:, 1]

print("Best Parameters:", random_search.best_params_)
print("=== Random Forest (Tuned) ===")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("MSE:", round(mean_squared_error(y_test, y_proba), 4))
print("R²:", round(r2_score(y_test, y_proba), 4))

# 9. 시각화: 첫 번째 결정 트리
plt.figure(figsize=(20, 10))
plot_tree(
    best_rf.estimators_[0],
    feature_names=X.columns,
    class_names=["Bad", "Good"],
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title("Random Forest (Tuned, All Features) - First Tree Visualization")
plt.show()
