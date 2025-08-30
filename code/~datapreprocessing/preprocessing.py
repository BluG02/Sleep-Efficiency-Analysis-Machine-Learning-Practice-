import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("D_S\\term_project\\Sleep_Efficiency.csv")

#Date-time 데이터 분할
# 문자열을 datetime으로 변환
df["Bedtime"] = pd.to_datetime(df["Bedtime"])
df["Wakeup time"] = pd.to_datetime(df["Wakeup time"])

# Bedtime에서 시(hour), 분(minute) 정보 추출
df["Bedtime_hour"] = df["Bedtime"].dt.hour
df["Bedtime_minute"] = df["Bedtime"].dt.minute

# Wakeup time에서 시(hour), 분(minute) 정보 추출
df["Wakeup_hour"] = df["Wakeup time"].dt.hour
df["Wakeup_minute"] = df["Wakeup time"].dt.minute

#---------- 도메인 지식을 활용하여 가중치를 줘볼까 했으나 취소------------
# # 22시~2시 사이에 취침한 경우를 이상적인 취침으로 간주
# df["Ideal_bedtime"] = df["Bedtime_hour"].apply(lambda x: 1 if x in [22, 23, 0, 1, 2] else 0)

# 원래 Bedtime, Wakeup time 컬럼 제거 / Deep sleep 제거
df.drop(columns=["Bedtime", "Wakeup time","Deep sleep percentage","ID","Sleep duration"], inplace=True)

#-----------------------------------------------------------
#인코딩
# 범주형 변수 인코딩 (이진 변수 → 0/1)
df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1})
df["Smoking status"] = df["Smoking status"].map({"No": 0, "Yes": 1})

#------------------------------------------------------------------

# 이상치 탐지 (IQR 방식)
# 이상치 탐지 및 출력 함수
def detect_outliers_iqr_full(df):
    outlier_info = {}
    for col in df.columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        # 이상치에 해당하는 값 추출
        outliers = df[(df[col] < lower) | (df[col] > upper)][col]
        if not outliers.empty:
            outlier_info[col] = {
                "lower_bound": round(lower, 2),
                "upper_bound": round(upper, 2),
                "n_outliers": len(outliers),
                "outlier_values": outliers.values
            }
    return outlier_info

# 전체 수치형 변수에 대해 이상치 탐지 수행
iqr_outliers = detect_outliers_iqr_full(df)

# # 이상치 탐지 결과 출력
# for col, info in iqr_outliers.items():
#     print(f"\n Feature: {col}")
#     print(f" - 하한값 (Lower Bound): {info['lower_bound']}")
#     print(f" - 상한값 (Upper Bound): {info['upper_bound']}")
#     print(f" - 이상치 개수: {info['n_outliers']}")
#     print(f" - 이상치 값들: {info['outlier_values']}")

# print("Caffeine consumption 중앙값: {}".format(df["Caffeine consumption"].median()))
# #시각화
# # Caffeine consumption
# # 이상치 경계 계산
# Q1 = df["Caffeine consumption"].quantile(0.25)
# Q3 = df["Caffeine consumption"].quantile(0.75)
# IQR = Q3 - Q1
# lower = Q1 - 1.5 * IQR
# upper = Q3 + 1.5 * IQR

# mean_val = df["Caffeine consumption"].mean()
# median_val = df["Caffeine consumption"].median()

# # Boxplot
# plt.figure(figsize=(6, 5))
# sns.boxplot(y=df["Caffeine consumption"])

# # 경계선 및 평균선 표시
# plt.axhline(lower, color='red', linestyle='--', label=f'Lower Bound: {lower:.2f}')
# plt.axhline(upper, color='blue', linestyle='--', label=f'Upper Bound: {upper:.2f}')
# plt.axhline(mean_val, color='green', linestyle='--', label=f'Mean: {mean_val:.2f}')
# plt.axhline(median_val, color='black', linestyle='-', linewidth=1.5, label=f'Median (Q2): {median_val:.2f}')

# # 레전드 및 제목
# plt.title("Caffeine Consumption - Boxplot\n(with Median, Mean, and IQR Bounds)")
# plt.legend()
# plt.tight_layout()
# plt.show()

# #Light sleep percentage
# # 이상치 경계 계산
# Q1 = df["Light sleep percentage"].quantile(0.25)
# Q3 = df["Light sleep percentage"].quantile(0.75)
# IQR = Q3 - Q1
# lower = Q1 - 1.5 * IQR
# upper = Q3 + 1.5 * IQR

# mean_val = df["Light sleep percentage"].mean()
# median_val = df["Light sleep percentage"].median()
# # Boxplot
# plt.figure(figsize=(6, 5))
# sns.boxplot(y=df["Light sleep percentage"])

# # 경계선 및 평균선 표시
# plt.axhline(lower, color='red', linestyle='--', label=f'Lower Bound: {lower:.2f}')
# plt.axhline(upper, color='blue', linestyle='--', label=f'Upper Bound: {upper:.2f}')
# plt.axhline(mean_val, color='green', linestyle='--', label=f'Mean: {mean_val:.2f}')
# plt.axhline(median_val, color='black', linestyle='-', linewidth=1.5, label=f'Median (Q2): {median_val:.2f}')

# # 레전드 및 제목
# plt.title("Light sleep percentage - Boxplot\n(with Median, Mean, and IQR Bounds)")
# plt.legend()
# plt.tight_layout()
# plt.show()


# Caffeine consumption의 이상치 제거
if "Caffeine consumption" in iqr_outliers:
    # 경계값 재계산
    Q1 = df["Caffeine consumption"].quantile(0.25)
    Q3 = df["Caffeine consumption"].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    # 이상치 행 인덱스 추출
    caffeine_outliers_idx = df[(df["Caffeine consumption"] < lower) | (df["Caffeine consumption"] > upper)].index

    # 해당 행 제거
    df = df.drop(index=caffeine_outliers_idx).reset_index(drop=True)

    # print(f"\nNumber of record removed: {len(caffeine_outliers_idx)}")
    # print(f"the number of record: {len(df)}")
else:
    print("\n⚠️ 'Caffeine consumption'에서 이상치가 발견되지 않았습니다.")
    

#------------------------------------------------------------------------------------

# #결측치
# # 결측치 개수 및 비율 계산
# missing_count = df.isnull().sum()
# missing_ratio = (missing_count / len(df)) * 100

# # 결측치 정보 정리
# missing_info = pd.DataFrame({
#     "Missing Count": missing_count,
#     "Missing Ratio (%)": missing_ratio
# })

# # 결측치가 있는 컬럼만 출력
# missing_info = missing_info[missing_info["Missing Count"] > 0].sort_values(by="Missing Count", ascending=False)

# print("결측치 탐색 결과:")
# print(missing_info)


# #결측치 들과 나이,성별 상관관계조사
# #성별/나이와의 상관관계 조사
# features = ["Caffeine consumption", "Awakenings", "Alcohol consumption", "Exercise frequency"]
# age_corr = df[["Age"] + features].corr()["Age"].sort_values(ascending=False)

# print("Correlation with Age:")
# print(age_corr)

# # 성별에 따른 평균 비교
# gender_grouped = df.groupby("Gender")[features].mean()
# print("\nAverage by gender:")
# print(gender_grouped)


#결측치처리
# 1. Caffeine consumption → Gender별 중앙값
df["Caffeine consumption"] = df.groupby("Gender")["Caffeine consumption"].transform(
    lambda x: x.fillna(x.median())
)

# 2. Awakenings → Gender별 평균
df["Awakenings"] = df.groupby("Gender")["Awakenings"].transform(
    lambda x: x.fillna(x.mean())
)

# 3. Alcohol consumption → Gender별 중앙값
df["Alcohol consumption"] = df.groupby("Gender")["Alcohol consumption"].transform(
    lambda x: x.fillna(x.median())
)

# 4. Exercise frequency → Gender별 평균
df["Exercise frequency"] = df.groupby("Gender")["Exercise frequency"].transform(
    lambda x: x.fillna(x.mean())
)
# # 결측치가 모두 제거되었는지 확인
# print("Number of remaining missing values:\n", df.isnull().sum())

# df.to_csv("D_S/term_project/Sleep_Efficiency_preprocessed.csv", index=False)