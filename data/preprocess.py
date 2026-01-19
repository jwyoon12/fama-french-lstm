import pandas as pd
import os

def preprocess_data():
    """
    다운로드된 Fama-French 팩터 데이터와 주식 수익률 데이터를 병합하고 전처리합니다.
    
    주요 작업:
    1. 원본 CSV 파일 로드
    2. 인덱스(날짜)를 Datetime 형식으로 변환 및 통일
    3. 동일한 날짜를 기준으로 두 데이터셋 병합 (Inner Join)
    4. 결측치 처리 (앞의 값으로 채우기 및 잔여 결측치 제거)
    """
    print("데이터 전처리 중...")
    
    # 프로젝트 루트 경로 설정
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # 원본 데이터 경로 설정
    factors_path = os.path.join(project_root, 'data', 'raw', 'ff_factors.csv')
    stocks_path = os.path.join(project_root, 'data', 'raw', 'stock_prices.csv')
    
    # 원본 파일이 존재하는지 확인
    if not os.path.exists(factors_path) or not os.path.exists(stocks_path):
        print("원본 데이터 파일이 없습니다. 먼저 다운로드 스크립트를 실행해 주세요.")
        return

    # CSV 파일 읽기 (첫 번째 컬럼을 인덱스로 사용)
    factors = pd.read_csv(factors_path, index_col=0)
    stocks = pd.read_csv(stocks_path, index_col=0)
    
    # 인덱스를 Datetime 객체로 변환하여 시간 기반 연산이 가능하도록 함
    factors.index = pd.to_datetime(factors.index)
    stocks.index = pd.to_datetime(stocks.index)
    
    # 데이터 병합: 주식 데이터와 팩터 데이터를 날짜 기준으로 합침
    # how='inner'를 사용하여 두 데이터셋 모두에 존재하는 날짜만 남김
    merged = stocks.join(factors, how='inner')
    
    # 결측치 처리:
    # ffill() - 앞의 데이터로 뒤의 빈 값을 채움 (데이터 누락 방지)
    # dropna() - 그럼에도 남은 결측치가 있는 행은 제거
    merged = merged.ffill().dropna()
    
    # 전처리 완료된 데이터 저장 경로 설정: data/processed/merged_data.csv
    output_path = os.path.join(project_root, 'data', 'processed', 'merged_data.csv')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 전처리된 데이터를 CSV 파일로 저장
    merged.to_csv(output_path)
    print(f"전처리된 병합 데이터를 다음 경로에 저장했습니다: {output_path}")
    
    return merged

if __name__ == "__main__":
    # 스크립트 단독 실행 시 전처리 수행
    preprocess_data()
