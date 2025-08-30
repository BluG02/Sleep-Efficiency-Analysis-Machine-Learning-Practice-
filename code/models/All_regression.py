#모든 feature에 대해 예측 수행하는모델
#모델:RandomForestRegressor
#베스트 파라미터: n_estimators=100,min_samples_split=2,max_depth=5
#모든 ModelingSet에대해 학습, TestSet으로 결과 출력
import pandas as pd
# from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
# 1) Load preprocessed data
df = pd.read_csv("D_S/term_project/ModelingSet.csv")

# 2) Split features and target
X = df.drop(columns=["Sleep efficiency"])
y = df["Sleep efficiency"]

model = RandomForestRegressor(
        n_estimators=150,
        min_samples_split=10,
        max_depth=5,
        random_state=42
)

# 5. StandardScaler 적용
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X)

model.fit(X_train_scaled,y)

testset=pd.read_csv("D_S\\term_project\TestSet.csv")
X_test = testset.drop(columns=["Sleep efficiency"])
y_test = testset["Sleep efficiency"]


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






