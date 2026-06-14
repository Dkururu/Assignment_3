import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder, OrdinalEncoder
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 모델 라이브러리 (설치되어 있지 않다면 pip install xgboost lightgbm 필요)
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# 1. 한글 폰트 설정 (EDA 시각화 다운로드 시 깨짐 방지)
plt.rcParams['font.family'] = 'Malgun Gothic' # Mac 유저는 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# STEP 01. 데이터 준비 (Data Preparation)
# ==========================================
print("=== STEP 01. 데이터 로드 및 구조 확인 ===")
# 데이터 불러오기 (본인 환경에 맞게 경로 수정 가능)
df = pd.read_csv('train.csv')

print(f"데이터 세트 기본 Shape: {df.shape}")
print(f"타겟 변수 명: SalePrice (회귀 분석)\n")

# 무의미한 식별자 ID 컬럼 제외
if 'Id' in df.columns:
    df = df.drop(columns=['Id'])

# 학습 데이터와 타겟 데이터 분리
X = df.drop(columns=['SalePrice'])
y = df['SalePrice']

# 훈련/테스트 데이터 세트 분할 (8:2)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# ==========================================
# STEP 02. 탐색적 데이터 분석 (EDA) 시각화 기능
# ==========================================
print("=== STEP 02. EDA 시각화 그래프 생성 ===")
# 보고서용 그래프가 필요할 때 이 주석을 해제하고 실행하시면 됩니다.
"""
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. 타겟 변수 분포 (Histogram)
sns.histplot(y, kde=True, ax=axes[0,0], color='#1f4e79')
axes[0,0].set_title('Target (SalePrice) 분포 확인')

# 2. 주요 품질 변수별 박스플롯 (Boxplot)
sns.boxplot(x='OverallQual', y='SalePrice', data=df, ax=axes[0,1], palette='Blues')
axes[0,1].set_title('주택 품질(OverallQual)별 가격 분포')

# 3. 주거 면적과 가격의 산점도 (Scatterplot)
sns.scatterplot(x='GrLivArea', y='SalePrice', data=df, ax=axes[1,0], alpha=0.5, color='#2e75b6')
axes[1,0].set_title('지상 주거 면적(GrLivArea) vs 주택 가격')

# 4. 상관관계 지수 핫맵 (Heatmap)
top_corr = df.select_dtypes(include=[np.number]).corr().nlargest(8, 'SalePrice')['SalePrice'].index
sns.heatmap(df[top_corr].corr(), annot=True, fmt=".2f", cmap='Blues', ax=axes[1,1])
axes[1,1].set_title('주요 변수 간 상관관계 매트릭스')

plt.tight_layout()
plt.savefig('EDA_Result_Plot.png', dpi=300)
plt.show()
print("-> EDA 시각화 결과가 'EDA_Result_Plot.png'로 저장되었습니다.\n")
"""


# ==========================================
# STEP 03 & 04. 파이프라인 및 특성 공학 함수 정의
# ==========================================
def build_experiment_pipeline(impute_strategy, encode_strategy, scale_strategy, feature_select=False, model_type='xgb'):
    """
    각 실험 조합(Base, Exp-1, Exp-2, Exp-3)에 맞는 가변적 파이프라인 빌더 함수
    """
    # 수치형 변수 및 범주형 변수 자동 분류
    # 단, 파생 변수를 생성할 기본 핵심 변수들은 유실되지 않도록 지정합니다.
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    
    # 3-1. 수치형 전처리 단계 (결측치 + 스케일러)
    num_transformers = []
    if impute_strategy == 'mean':
        num_transformers.append(('imputer', SimpleImputer(strategy='mean')))
    elif impute_strategy == 'median':
        num_transformers.append(('imputer', SimpleImputer(strategy='median')))
    elif impute_strategy == 'most_frequent':
        num_transformers.append(('imputer', SimpleImputer(strategy='most_frequent')))
        
    if scale_strategy == 'Standard':
        num_transformers.append(('scaler', StandardScaler()))
    elif scale_strategy == 'MinMax':
        num_transformers.append(('scaler', MinMaxScaler()))
    elif scale_strategy == 'Robust':
        num_transformers.append(('scaler', RobustScaler()))
        
    num_pipe = Pipeline(num_transformers)
    
    # 3-2. 범주형 전처리 단계 (결측치 최빈값 대체 + 인코딩)
    cat_transformers = [('imputer', SimpleImputer(strategy='most_frequent'))]
    if encode_strategy == 'One-Hot':
        cat_transformers.append(('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)))
    elif encode_strategy == 'Label':
        # Scikit-learn Pipeline 관리를 위해 OrdinalEncoder로 구현 (LabelEncoder와 작동 동일)
        cat_transformers.append(('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)))
        
    cat_pipe = Pipeline(cat_transformers)
    
    # ColumnTransformer 로 결합
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipe, num_cols),
            ('cat', cat_pipe, cat_cols)
        ]
    )
    
    # 파이프라인 최종 스텝 배열 정의
    pipeline_steps = [('preprocessor', preprocessor)]
    
    # STEP 04. 변수 선택 (Feature Selection) 포함 여부
    if feature_select:
        # 상위 25개 핵심 변수 자동 추출 알고리즘 적용
        pipeline_steps.append(('selector', SelectKBest(score_func=f_regression, k=25)))
        
    # STEP 05. 예측 모델 선택
    if model_type == 'lr':
        pipeline_steps.append(('model', LinearRegression()))
    elif model_type == 'rf':
        pipeline_steps.append(('model', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)))
    elif model_type == 'xgb':
        pipeline_steps.append(('model', XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.08, random_state=42, n_jobs=-1)))
    elif model_type == 'lgbm':
        pipeline_steps.append(('model', LGBMRegressor(n_estimators=150, max_depth=5, learning_rate=0.08, random_state=42, verbose=-1)))
        
    return Pipeline(pipeline_steps)


# ==========================================
# 3-4. 파생 변수 생성 (Derived Features) 
# ==========================================
# 원본 데이터 오염 방지를 위해 카피본 생성 후 필수 파생변수 생성 규칙 적용
X_train_engineered = X_train.copy()
X_test_engineered = X_test.copy()

for target_df in [X_train_engineered, X_test_engineered]:
    # 파생변수 1: TotalSF (지상층 면적 + 지하 면적 합산 = 실제 총 사용면적)
    target_df['TotalSF'] = target_df['GrLivArea'] + target_df['TotalBsmtSF'].fillna(0)
    # 파생변수 2: HouseAge (판매 시점 기준 건물 연식 = 과제 기준 년도인 2026년 기준 역산)
    target_df['HouseAge'] = 2026 - target_df['YearBuilt']
    # 파생변수 3: TotalBath (총 욕실 개수 변수화)
    target_df['TotalBath'] = target_df['FullBath'] + (0.5 * target_df['HalfBath'].fillna(0))


# ==========================================
# STEP 05. 본격적인 조합 실험 및 비교 (Evaluation)
# ==========================================
experiment_metrics = {}

def evaluate_and_record(name, pipeline_obj, train_data, test_data):
    """모델 학습 후 가중치 지표(RMSE, MAE, R2)를 추출하는 함수"""
    pipeline_obj.fit(train_data, y_train)
    preds = pipeline_obj.predict(test_data)
    
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    
    experiment_metrics[name] = {'RMSE': round(rmse, 2), 'MAE': round(mae, 2), 'R2 Score': round(r2, 4)}
    print(f"[{name}] 실행 완료 -> R2: {round(r2, 4)}")

print("=== 조합별 실험 파이프라인 구동 ===")

# --- 1) Base 실험 ---
# 조건: 특성공학 없음, 인코딩 없음, 스케일링 없음. (결측치 최소 처리를 위해 dropna 처리 후 선형 회귀)
X_train_base = X_train.select_dtypes(include=[np.number]).dropna(axis=1)
X_test_base = X_test[X_train_base.columns]
base_pipe = Pipeline([('model', LinearRegression())])
evaluate_and_record('Base', base_pipe, X_train_base, X_test_base)

# --- 2) Exp-1 실험 ---
# 조건: Mean Imputation / One-Hot Encoding / StandardScaler / Feature Selection X / 모델: XGBoost
pipe_exp1 = build_experiment_pipeline(impute_strategy='mean', encode_strategy='One-Hot', scale_strategy='Standard', feature_select=False, model_type='xgb')
evaluate_and_record('Exp-1', pipe_exp1, X_train_engineered, X_test_engineered)

# --- 3) Exp-2 실험 ---
# 조건: Median Imputation / Label(Ordinal) Encoding / MinMaxScaler / Feature Selection O / 모델: LightGBM
pipe_exp2 = build_experiment_pipeline(impute_strategy='median', encode_strategy='Label', scale_strategy='MinMax', feature_select=True, model_type='lgbm')
evaluate_and_record('Exp-2', pipe_exp2, X_train_engineered, X_test_engineered)

# --- 4) Exp-3 실험 ---
# 조건: Most Frequent Imputation / One-Hot Encoding / RobustScaler / Feature Selection O / 모델: RandomForest
pipe_exp3 = build_experiment_pipeline(impute_strategy='most_frequent', encode_strategy='One-Hot', scale_strategy='Robust', feature_select=True, model_type='rf')
evaluate_and_record('Exp-3', pipe_exp3, X_train_engineered, X_test_engineered)


# ==========================================
# [가산점 요건] GridSearchCV를 이용한 하이퍼파라미터 최적화 실험
# ==========================================
print("\n=== [가산점] Exp-3 최적화를 위한 GridSearchCV 적용 ===")
param_grid = {
    'model__n_estimators': [100, 200],
    'model__max_depth': [6, 8]
}
# 가장 성능이 우수한 구조에 튜닝 결합
grid_search = GridSearchCV(pipe_exp3, param_grid, cv=3, scoring='r2', n_jobs=-1)
grid_search.fit(X_train_engineered, y_train)
grid_best_preds = grid_search.predict(X_test_engineered)

grid_rmse = np.sqrt(mean_squared_error(y_test, grid_best_preds))
grid_mae = mean_absolute_error(y_test, grid_best_preds)
grid_r2 = r2_score(y_test, grid_best_preds)
experiment_metrics['Exp-3 (GridSearchCV)'] = {'RMSE': round(grid_rmse, 2), 'MAE': round(grid_mae, 2), 'R2 Score': round(grid_r2, 4)}
print(f"GridSearchCV 최적 튜닝 완료 -> Best R2: {round(grid_r2, 4)}\n")


# ==========================================
# 5. 최종 실험 비교 결과 표 출력 (최종 레포트용 데이터)
# ==========================================
print("=== 5. 최종 실험 비교 항목 표 ===")
results_df = pd.DataFrame(experiment_metrics).T
print(results_df)