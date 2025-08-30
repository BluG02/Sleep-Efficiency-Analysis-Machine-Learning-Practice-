#모든 feature에 대해 분류 수행하는모델 기준:0.85
#모델:GradientBoostingRegressor
#베스트 파라미터: n_estimators=132,min_samples_split=5,max_depth=10
#모든 ModelingSet에대해 학습, TestSet으로 결과 출력
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
# 1) Load preprocessed data
df = pd.read_csv("D_S/term_project/ModelingSet.csv")

# 2) Split features and target
df = pd.read_csv("D_S\\term_project\ModelingSet.csv")
df['Sleep_Label'] = (df['Sleep efficiency'] >= 0.85).astype(int)

# Feature / Target 분리 (모든 feature 사용)
X = df.drop(columns=['Sleep efficiency', 'Sleep_Label','REM sleep percentage','Light sleep percentage'])
y = df['Sleep_Label']

# 5. StandardScaler 적용
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X)

model = RandomForestClassifier(
    n_estimators=70,
    max_depth=10,
    min_samples_split=2,
    random_state=42
)

model.fit(X_train_scaled,y)

testset=pd.read_csv("D_S\\term_project\TestSet.csv")
testset['Sleep_Label'] = (testset['Sleep efficiency'] >= 0.85).astype(int)
# Feature / Target 분리 (모든 feature 사용)
X_test = testset.drop(columns=['Sleep efficiency', 'Sleep_Label','REM sleep percentage','Light sleep percentage'])
y_test = testset['Sleep_Label']

# 7) Scale the test features using the already-fitted scaler
X_test_scaled = scaler.transform(X_test)
# 8) Use the trained model to predict on the test set
predictions = model.predict(X_test_scaled)

# True vs Predicted를 나란히 비교
results = pd.DataFrame({
    'True':      y_test.values,
    'Predicted': predictions
}, index=y_test.index)

print("True vs Predicted (TestSet):")
print(results)








