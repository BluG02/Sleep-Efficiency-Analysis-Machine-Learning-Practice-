import pandas as pd

# 1) 원본 데이터 불러오기
df = pd.read_csv("D_S\\term_project\Sleep_Efficiency_preprocessed.csv")

# 2) 맨 아래 10개 레코드를 TestSet으로 분리
test_df = df.tail(10)
test_df.to_csv("TestSet.csv", index=False)

# 3) 나머지 레코드(맨 아래 10개 제외)를 ModelingSet으로 저장
modeling_df = df.iloc[:-10]
modeling_df.to_csv("ModelingSet.csv", index=False)
