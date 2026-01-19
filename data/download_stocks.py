import yfinance as yf
import pandas as pd
import os

def download_stock_prices(tickers=['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'NVDA', 'BRK-B', 'JNJ', 'V'], start_date='2020-01-01', end_date='2024-12-31'):
    """
    yfinance 라이브러리를 사용하여 지정된 티커(Tickers) 목록의 주가 데이터를 다운로드합니다.
    
    매개변수:
    - tickers: 다운로드할 주식 종목 코드 리스트 (기본값: S&P 500 주요 10종목)
    - start_date: 데이터 시작일
    - end_date: 데이터 종료일
    """
    print(f"{len(tickers)}개 종목의 주가 데이터를 다운로드 중...")
    
    # yfinance를 사용하여 대량의 종목 데이터를 일괄 다운로드
    data = yf.download(tickers, start=start_date, end=end_date)
    
    # 여러 종목을 한꺼번에 받을 경우 데이터프레임의 컬럼이 MultiIndex(예: ['Adj Close', 'AAPL']) 구조를 가짐
    if isinstance(data.columns, pd.MultiIndex):
        # 'Adj Close'(수정 종가) 데이터가 있으면 우선적으로 사용
        if 'Adj Close' in data.columns.levels[0]:
            data = data['Adj Close']
        # 'Adj Close'가 없으면 일반 'Close'(종가) 사용
        else:
            data = data['Close']
    else:
        # 단일 종목이거나 구버전 yfinance 대응
        if 'Adj Close' in data.columns:
            data = data['Adj Close']
        else:
            data = data['Close']
    
    # 주가 데이터를 바탕으로 일간 수익률(Percentage Change) 계산
    # 첫 번째 행은 이전 데이터가 없어 결측치(NaN)가 발생하므로 dropna()로 제거
    returns = data.pct_change().dropna()
    
    # 프로젝트 루트 경로 계산
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # 저장 경로: data/raw/stock_prices.csv
    output_path = os.path.join(project_root, 'data', 'raw', 'stock_prices.csv')
    
    # 디렉토리 생성
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 계산된 수익률 데이터를 CSV로 저장
    returns.to_csv(output_path)
    print(f"주식 수익률 데이터를 다음 경로에 저장했습니다: {output_path}")
    
    return returns

if __name__ == "__main__":
    # 스크립트 단독 실행 시 주가 다운로드 수행
    download_stock_prices()
