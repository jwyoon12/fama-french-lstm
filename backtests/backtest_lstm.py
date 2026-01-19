import torch
import pandas as pd
import numpy as np
import os
import sys

# 프로젝트 루트 경로 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.lstm_predictor import LSTMFactorPredictor

def backtest_lstm():
    """
    학습된 LSTM 모델을 사용하여 동적 가중치 전략의 백테스트를 수행합니다.
    예측된 팩터 수익률을 바탕으로 가중치를 조절한 전략과 균등 가중치(Baseline) 전략의 Sharpe Ratio를 비교합니다.
    """
    print("LSTM 백테스트 실행 중...")
    
    # 1. 데이터 로드
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, 'data', 'processed', 'merged_data.csv')
    df = pd.read_csv(data_path, index_col=0)
    
    # 2. 모델 로드 및 설정
    input_size = df.shape[1]
    model = LSTMFactorPredictor(input_size=input_size, output_size=3)
    checkpoint_path = os.path.join(project_root, 'models', 'checkpoints', 'best_model.pth')
    
    if os.path.exists(checkpoint_path):
        # 최적의 모델 가중치 불러오기
        model.load_state_dict(torch.load(checkpoint_path))
    else:
        print("체크포인트 파일을 찾을 수 없습니다. 학습을 먼저 진행해 주세요.")
        return
        
    model.eval() # 평가 모드
    
    # 데이터 준비
    data = df.values.astype(np.float32)
    seq_length = 20
    
    predictions = []
    actuals = []
    
    # 3. 슬라이딩 윈도우 방식으로 미래 팩터 수익률 예측
    for i in range(len(data) - seq_length):
        x = torch.from_numpy(data[i:i+seq_length, :]).unsqueeze(0) # (1, 20, 피처수)
        with torch.no_grad():
            pred = model(x).squeeze().numpy()
            predictions.append(pred) # 모델이 예측한 다음 날의 SMB, HML, Mom
            actuals.append(data[i+seq_length, -3:]) # 실제 다음 날의 팩터 수익률
            
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    # 4. 전략 성과 계산
    # 베이스라인(Baseline): 3개 팩터에 동일한 비중(1/3씩)으로 투자
    baseline_returns = actuals.mean(axis=1)
    
    # LSTM 전략: 예측된 수익률에 Softmax를 적용하여 가중치 산출 (수익률이 높을 것으로 예상되는 팩터에 더 많은 비중)
    weights = np.exp(predictions) / np.exp(predictions).sum(axis=1, keepdims=True)
    lstm_returns = (weights * actuals).sum(axis=1)
    
    # 5. Sharpe Ratio 계산 함수 (무위험 수익률 0 가정)
    def sharpe(rets):
        # 연환산 Sharpe Ratio: (연평균 수익률 / 연평균 변동성)
        return np.sqrt(252) * rets.mean() / rets.std()
    
    b_sharpe = sharpe(baseline_returns)
    l_sharpe = sharpe(lstm_returns)
    
    print(f"베이스라인 Sharpe Ratio: {b_sharpe:.4f}")
    print(f"LSTM 전략 Sharpe Ratio: {l_sharpe:.4f}")
    
    # 6. 백테스트 결과 저장
    results_dir = os.path.join(project_root, 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    with open(os.path.join(results_dir, 'lstm_performance.md'), 'w') as f:
        f.write("# LSTM 강화 전략 성능 결과\n\n")
        f.write(f"- 베이스라인(균등 가중) Sharpe Ratio: {b_sharpe:.4f}\n")
        f.write(f"- LSTM(동적 가중) Sharpe Ratio: {l_sharpe:.4f}\n")
        f.write(f"- 개선 정도 (Improvement): {l_sharpe - b_sharpe:.4f}\n")
        
    print(f"백테스트 결과가 다음 경로에 저장되었습니다: {results_dir}/lstm_performance.md")

if __name__ == "__main__":
    backtest_lstm()

if __name__ == "__main__":
    backtest_lstm()
