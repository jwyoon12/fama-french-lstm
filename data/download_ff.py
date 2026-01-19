import pandas_datareader.data as web
import os

def download_ff_factors():
    """
    Kenneth French Data Library에서 Fama-French 3요소 및 모멘텀 요소 데이터를 다운로드합니다.
    
    주요 포함 요소:
    - Mkt-RF: 시장 초과 수익률 (Market Excess Return)
    - SMB: 규모 효과 (Small Minus Big)
    - HML: 가치 효과 (High Minus Low)
    - RF: 무위험 이자율 (Risk-Free Rate)
    - Mom: 모멘텀 효과 (Momentum)
    """
    print("Fama-French 팩터 다운로드 중...")
    
    # 3가지 팩터: Market, SMB, HML 및 RF 불러오기 (데이터 시작일: 2020-01-01)
    # pandas_datareader를 사용하여 Kenneth French 라이브러리에 직접 접근합니다.
    ff_3_factors = web.DataReader('F-F_Research_Data_Factors', 'famafrench', start='2020-01-01')[0]
    
    # 모멘텀(Momentum) 팩터 따로 불러오기
    ff_mom_factor = web.DataReader('F-F_Momentum_Factor', 'famafrench', start='2020-01-01')[0]
    
    # 3요소 데이터와 모멘텀 데이터를 인덱스(날짜)를 기준으로 병합
    factors = ff_3_factors.merge(ff_mom_factor, left_index=True, right_index=True)
    
    # 분석의 편의를 위해 컬럼명을 명확하게 변경
    factors.columns = ['Mkt-RF', 'SMB', 'HML', 'RF', 'Mom']
    
    # Fama-French 데이터 라이브러리의 값은 백분율(%) 단위이므로, 100으로 나누어 소수점 형태의 수익률로 변환
    factors = factors / 100.0
    
    # 프로젝트 루트 경로 계산 (현재 파일 위치 기준 상위-상위 폴더)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # 파일 저장 경로 설정: data/raw/ff_factors.csv
    output_path = os.path.join(project_root, 'data', 'raw', 'ff_factors.csv')
    
    # 저장할 디렉토리가 없으면 생성 (data/raw/)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 데이터프레임을 CSV 파일로 저장
    factors.to_csv(output_path)
    print(f"Fama-French 팩터를 다음 경로에 저장했습니다: {output_path}")
    
    return factors

if __name__ == "__main__":
    # 스크립트 단독 실행 시 다운로드 함수 호출
    download_ff_factors()
