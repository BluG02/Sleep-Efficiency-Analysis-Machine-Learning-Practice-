# Use_models.py

import os
import pandas as pd

# 1) 경로 설정:
#    - 이 스크립트와 All_*.py 파일이 같은 디렉터리에 있다고 가정
#    - 만약 다른 경로에 있으면, 적절히 상대경로/절대경로를 수정하세요.
HERE = os.path.dirname(os.path.abspath(__file__))

# 2) 학습된 분류 모델 & 스케일러 불러오기
#    All_classification.py 내부에 전역변수로 정의된 model, scaler를 참조
import sys
sys.path.append(HERE)  # 같은 디렉터리에서 import 가능하도록
from All_classification import model as clf_model, scaler as clf_scaler

# 3) 학습된 회귀 모델 & 스케일러 불러오기
from All_regression import model as reg_model, scaler as reg_scaler

# 4) 예측 대상 CSV 파일 경로
#    예) TestSet.csv가 이 스크립트와 같은 폴더에 있다고 가정
TEST_CSV_PATH = os.path.join(HERE, "TestSet.csv")

# 5) TestSet.csv 로드
#    이 파일은 적어도 'Sleep efficiency' 컬럼을 포함하고 있어야 합니다.
df_test = pd.read_csv(TEST_CSV_PATH)

# ┌─────────────────────────────────────────────────────────────┐
# │ (1) 분류(Classification) 예측 수행                            │
# └─────────────────────────────────────────────────────────────┘
# 5-1) 분류 모델에 입력할 피처(Feature)만 추출
#      - 학습할 때 All_classification.py 내부에서도 똑같이 'Sleep efficiency' 컬럼을 드랍하고 스케일링함
X_test_clf = df_test.drop(columns=["Sleep efficiency"])

# 5-2) 스케일러로 표준화
#      - All_classification.py에서 학습 시 사용된 scaler를 그대로 씁니다.
X_test_clf_scaled = clf_scaler.transform(X_test_clf)

# 5-3) 분류 모델로 예측 (0 또는 1)
clf_preds = clf_model.predict(X_test_clf_scaled)

# 5-4) (선택) 실제 레이블이 있다면 출력(없어도 상관없음)
#      TestSet.csv에 'Sleep efficiency'가 있으므로,
#      분류 기준(0.85 이상 → 1, 미만 → 0)으로 실제 레이블을 생성해 볼 수 있습니다.
actual_labels = (df_test["Sleep efficiency"] >= 0.85).astype(int)

print("== [Classification] 분류 예측 결과 ==")
print("예측된 Sleep_Label (0 or 1):")
print(clf_preds)
print()
print("실제 Sleep_Label (테스트 데이터 기준):")
print(actual_labels.values)
print("")

# ┌─────────────────────────────────────────────────────────────┐
# │ (2) 회귀(Regression) 예측 수행                                │
# └─────────────────────────────────────────────────────────────┘
# 6-1) 회귀 모델에 입력할 피처(Feature)만 추출
#      - 학습할 때 All_regression.py 내부에서도 똑같이 'Sleep efficiency' 컬럼을 드랍하고 스케일링함
X_test_reg = df_test.drop(columns=["Sleep efficiency"])

# 6-2) 스케일러로 표준화
#      - All_regression.py에서 학습 시 사용된 scaler를 그대로 씁니다.
X_test_reg_scaled = reg_scaler.transform(X_test_reg)

# 6-3) 회귀 모델로 수면 효율(연속값) 예측
reg_preds = reg_model.predict(X_test_reg_scaled)

print("== [Regression] 회귀 예측 결과 ==")
print("예측된 Sleep Efficiency (Continuous):")
print(reg_preds)
print()
print("실제 Sleep Efficiency:")
print(df_test["Sleep efficiency"].values)
