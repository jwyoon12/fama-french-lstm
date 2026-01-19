import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import os
import sys

# 프로젝트 루트 경로를 시스템 경로에 추가하여 다른 모듈(models 등)을 불러올 수 있게 합니다.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.lstm_predictor import LSTMFactorPredictor

def create_sequences(data, seq_length):
    """
    시계열 데이터를 LSTM 학습에 적합한 시퀀스 형태로 변환합니다.
    
    매개변수:
    - data: 전체 데이터 (넘파이 배열)
    - seq_length: 한 번에 모델에 입력할 시점의 길이 (예: 과거 20일치)
    
    반환값:
    - xs: (학습 샘플 수, 시퀀스 길이, 피처 수) 형태의 입력 데이터
    - ys: (학습 샘플 수, 출력 피처 수) 형태의 타겟 데이터 (마지막 3개 팩터: SMB, HML, Mom)
    """
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        # i부터 i+seq_length 전까지의 데이터를 입력(x)으로 설정
        x = data[i:(i + seq_length), :]
        # i+seq_length 시점의 마지막 3개 열(팩터 수익률)을 타겟(y)으로 설정
        y = data[i + seq_length, -3:]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def train_model():
    """
    LSTM 모델을 학습시키고 최적의 모델 가중치를 저장하는 메인 함수입니다.
    """
    print("LSTM 모델 학습 시작...")
    
    # 데이터 경로 설정 및 로드
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, 'data', 'processed', 'merged_data.csv')
    
    if not os.path.exists(data_path):
        print("전처리된 데이터가 없습니다. 먼저 preprocess.py를 실행해 주세요.")
        return

    # 데이터 읽기 및 float32 형식의 넘파이 배열로 변환
    df = pd.read_csv(data_path, index_col=0)
    data = df.values.astype(np.float32)
    
    # 하이퍼파라미터 설정: 과거 20일 데이터를 보고 다음 날을 예측
    seq_length = 20
    X, y = create_sequences(data, seq_length)
    
    # 데이터셋 분할: 앞쪽 80%는 학습용, 뒤쪽 20%는 검증용으로 사용
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # 파이토치 DataLoader 생성 (배치 처리 및 데이터 셔플용)
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    
    # 모델, 손실 함수, 옵티마이저 초기화
    # input_size는 데이터의 전체 열 개수, output_size는 3(팩터 예측)
    model = LSTMFactorPredictor(input_size=data.shape[1], output_size=3)
    criterion = nn.MSELoss() # 회귀 문제이므로 평균 제곱 오차 사용
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 50
    best_loss = float('inf')
    
    # 학습 루프 시작
    for epoch in range(epochs):
        model.train() # 학습 모드 설정
        train_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()      # 그래디언트 초기화
            output = model(batch_X)    # 모델 예측
            loss = criterion(output, batch_y) # 손실 계산
            loss.backward()            # 역전파
            optimizer.step()           # 파라미터 업데이트
            train_loss += loss.item()
            
        model.eval() # 평가 모드 설정 (드롭아웃 방지)
        val_loss = 0
        with torch.no_grad(): # 검증 시에는 그래디언트 계산 불필요
            for batch_X, batch_y in test_loader:
                output = model(batch_X)
                loss = criterion(output, batch_y)
                val_loss += loss.item()
        
        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(test_loader)
        
        # 검증 손실이 기존 최고점보다 낮으면 모델 저장
        if avg_val < best_loss:
            best_loss = avg_val
            checkpoint_dir = os.path.join(project_root, 'models', 'checkpoints')
            os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'best_model.pth'))
            
        # 10 에포크마다 진행 상황 출력
        if (epoch + 1) % 10 == 0:
            print(f"에포크 {epoch+1}/{epochs}, 학습 손실: {avg_train:.6f}, 검증 손실: {avg_val:.6f}")

    print("모델 학습 완료.")

if __name__ == "__main__":
    train_model()
