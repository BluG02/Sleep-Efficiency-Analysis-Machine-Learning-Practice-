# Use_drop_models.py

import os
import sys
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# 1) 현재 스크립트 위치(디렉터리)를 PATH에 추가
#    -> Drop_*.py 파일을 동일 폴더에서 import하기 위함
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)

# 2) Drop_classification.py 에 정의된 분류 모델 & 스케일러 가져오기
#    - 이 파일에는 전역 변수로 이미 학습된 `model` (RandomForestClassifier)과
#      `scaler` (StandardScaler)가 정의되어 있음
from Drop_classification import model as clf_model, scaler as clf_scaler

# 3) Drop_regression.py 에 정의된 회귀 모델 & 스케일러 가져오기
#    - 이 파일에는 전역 변수로 이미 학습된 `model` (GradientBoostingRegressor)과
#      `scaler` (StandardScaler)가 정의되어 있음
from Drop_regression import model as reg_model, scaler as reg_scaler

# 4) 예측 대상 CSV 파일 경로 지정
#    - 이 스크립트와 동일한 디렉터리에 TestSet.csv가 있어야 합니다.
TEST_CSV_PATH = os.path.join(HERE, "TestSet.csv")

# 5) TestSet.csv 로드
df_test = pd.read_csv(TEST_CSV_PATH)

# ┌────────────────────────────────────────────────────────────────────────────
# │ (1) 분류(Classification) 예측 수행: “REM sleep percentage” & “Light sleep percentage” 제외
# └────────────────────────────────────────────────────────────────────────────
# 5-1) 분류 모델에서 사용했던 피처와 동일하게, 우선 “Sleep efficiency” 컬럼 제거
#      그 후 “REM sleep percentage”, “Light sleep percentage”도 드랍
X_test_clf = df_test.drop(columns=["Sleep efficiency",
                                   "REM sleep percentage",
                                   "Light sleep percentage"])

# 5-2) 이미 학습된 clf_scaler 로 표준화(transform) 수행
X_test_clf_scaled = clf_scaler.transform(X_test_clf)

# 5-3) 분류 모델로 예측 (0 또는 1)
clf_preds = clf_model.predict(X_test_clf_scaled)

# 5-4) (선택) 실제 레이블을 만들어서 같이 비교해볼 수 있음
#       TestSet.csv에 들어있는 실제 Sleep efficiency 값을 기준으로
#       0.85 이상 → 1, 미만 → 0
actual_labels = (df_test["Sleep efficiency"] >= 0.85).astype(int)

print("== [Drop Classification] 분류 예측 결과 ==")
print("예측된 Sleep_Label (0 or 1):")
print(clf_preds)
print()
print("실제 Sleep_Label (0 or 1):")
print(actual_labels.values)
print("\n")  # 구분을 위해 한 줄 띄우기

# ┌────────────────────────────────────────────────────────────────────────────
# │ (2) 회귀(Regression) 예측 수행: “REM sleep percentage” & “Light sleep percentage” 제외
# └────────────────────────────────────────────────────────────────────────────
# 6-1) 회귀 모델에서 사용했던 피처와 동일하게, “Sleep efficiency” 컬럼 제거
#      그 후 “REM sleep percentage”, “Light sleep percentage”도 드랍
X_test_reg = df_test.drop(columns=["Sleep efficiency",
                                   "REM sleep percentage",
                                   "Light sleep percentage"])

# 6-2) 이미 학습된 reg_scaler 로 표준화(transform) 수행
X_test_reg_scaled = reg_scaler.transform(X_test_reg)

# 6-3) 회귀 모델로 연속형 Sleep efficiency 예측
reg_preds = reg_model.predict(X_test_reg_scaled)

print("== [Drop Regression] 회귀 예측 결과 ==")
print("예측된 Sleep Efficiency (연속값):")
print(reg_preds)
print()
print("실제 Sleep Efficiency:")
print(df_test["Sleep efficiency"].values)
