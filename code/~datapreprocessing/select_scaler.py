import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

# 1) 데이터 불러오기 (경로를 실제 위치로 수정하세요)
df = pd.read_csv("D_S\\term_project\Sleep_Efficiency_preprocessed.csv")
X = df.drop('Sleep efficiency', axis=1)
y_reg = df['Sleep efficiency']

# threshold: 도메인 정보를 이용해 0.85
y_cls = (y_reg >= 0.85).astype(int)

# 2) 비교할 스케일러 정의
scalers = {
    'StandardScaler': StandardScaler(),
    'MinMaxScaler': MinMaxScaler(),
    'RobustScaler': RobustScaler()
}

# 3) 회귀 모델 성능 비교
print('=== Regression (Linear Regression) ===')
for name, scaler in scalers.items():
    pipe = Pipeline([
        ('scaler', scaler),
        ('model', LinearRegression())
    ])
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    # neg_root_mean_squared_error는 음수로 반환되므로 부호를 바꿔 RMSE 구함
    rmse = -cross_val_score(pipe, X, y_reg, cv=kf, scoring='neg_root_mean_squared_error')
    r2  =  cross_val_score(pipe, X, y_reg, cv=kf, scoring='r2')
    print(f'\n{name}:')
    print(f'  Mean RMSE: {rmse.mean():.4f} ± {rmse.std():.4f}')
    print(f'  Mean R²:   {r2.mean():.4f} ± {r2.std():.4f}')

# 4) 분류 모델 성능 비교
print('\n=== Classification (Random Forest) ===')
for name, scaler in scalers.items():
    pipe = Pipeline([
        ('scaler', scaler),
        ('model', RandomForestClassifier(random_state=42))
    ])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    acc = cross_val_score(pipe, X, y_cls, cv=skf, scoring='accuracy')
    print(f'\n{name}:')
    print(f'  Mean Accuracy: {acc.mean():.4f} ± {acc.std():.4f}')








# 2. 마지막 10개 레코드 추출
last10 = df.tail(10)

# 3. 나머지 레코드 (마지막 10개를 제외)
remaining = df.iloc[:-10]

# 4. 각각 새로운 파일로 저장
# last10.to_csv('D_S\\term_project\TestSet.csv', index=False)
# remaining.to_csv('D_S\\term_project\ModelingSet.csv', index=False)
df1=pd.read_csv('D_S\\term_project\TestSet.csv')
df2=pd.read_csv('D_S\\term_project\ModelingSet.csv')
print(df1.shape)
print(df2.shape)

