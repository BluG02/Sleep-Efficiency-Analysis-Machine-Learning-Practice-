import pandas as pd
import numpy as np


df = pd.read_csv("D_S\\term_project\Sleep_Efficiency.csv")

#Bedtime과 Wakeup time(string)을 datetime으로 변환
df['Bedtime_parsed'] = pd.to_datetime(df['Bedtime'])
df['Wakeup_parsed'] = pd.to_datetime(df['Wakeup time'])

#Wakeup 시간이 Bedtime 시간보다 같거나 이전이면 하루(1일)를 더해 조정
df['Wakeup_adjusted'] = df.apply(
    lambda row: row['Wakeup_parsed'] + pd.Timedelta(days=1)
    if row['Wakeup_parsed'] <= row['Bedtime_parsed']
    else row['Wakeup_parsed'],
    axis=1
)

#두 시점의 차이를 시간(hour) 단위로 계산
df['Computed_duration_hours'] = (
    df['Wakeup_adjusted'] - df['Bedtime_parsed']
).dt.total_seconds() / 3600.0

# 기존 'Sleep duration'과 계산값이 같은지 비교 (소수점 오차 허용)
df['Matches_duration'] = np.isclose(
    df['Computed_duration_hours'],
    df['Sleep duration'],
    atol=1e-6
)

# 6) 전체 레코드 수, 일치하는 개수, 불일치하는 개수 확인
total_rows = len(df)
matching = df['Matches_duration'].sum()
non_matching = total_rows - matching

print(f"Total number of records: {total_rows}")
print(f"Number of records where the calculated value matches Sleep duration.: {matching}")
print(f"Number of mismatched records.: {non_matching}")


