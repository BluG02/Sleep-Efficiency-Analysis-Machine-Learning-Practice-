import pandas as pd
import matplotlib.pyplot as plt

# 1) 데이터 불러오기
df = pd.read_csv("D_S\\term_project\Sleep_Efficiency_tuned.csv")

# 2) 확인할 컬럼명 정의
required_columns = ['Bedtime_hour', 'Bedtime_minute', 'Wakeup_hour', 'Wakeup_minute']

# 3) 컬럼 존재 여부 체크
for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found in the dataset.")

# 4) 컬럼별 히스토그램 그리기
for col in required_columns:
    plt.figure(figsize=(8, 4))
    # hour 컬럼은 0~23, minute 컬럼은 0~59를 기준으로 bin 개수 설정
    bins = 24 if 'hour' in col else 60
    plt.hist(df[col].dropna(), bins=bins, edgecolor='black')
    plt.title(f'Histogram of {col}')
    plt.xlabel(col)
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.show()
