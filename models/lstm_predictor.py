import torch
import torch.nn as nn

class LSTMFactorPredictor(nn.Module):
    """
    팩터 가중치(Factor Loadings)를 예측하기 위한 LSTM 모델 클래스입니다.
    과거의 수익률, 변동성 등의 시계열 데이터를 입력받아 미래의 적절한 팩터 비중을 출력합니다.
    """
    def __init__(self, input_size, hidden_size=64, num_layers=2, output_size=3, dropout=0.2):
        """
        모델의 구조를 정의합니다.
        
        매개변수:
        - input_size: 입력 피처의 개수 (예: 종목별 수익률 + 팩터 데이터의 총합)
        - hidden_size: LSTM 은닉층의 뉴런 개수 (기본값: 64)
        - num_layers: LSTM 층의 개수 (기본값: 2)
        - output_size: 출력값의 개수 (예: SMB, HML, Mom 세 팩터의 예측 가중치)
        - dropout: 과적합 방지를 위한 드롭아웃 비율
        """
        super(LSTMFactorPredictor, self).__init__()
        
        # LSTM 레이어 설정:
        # batch_first=True는 입력 데이터의 형태가 (Batch, Sequence, Feature)임을 의미합니다.
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        
        # 드롭아웃 레이어
        self.dropout = nn.Dropout(dropout)
        
        # 전결합층(Fully Connected Layer): LSTM의 마지막 출력을 원하는 출력 크기로 변환
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        """
        데이터의 순전파(Forward Pass) 과정을 정의합니다.
        
        입력 x의 형태: (Batch Size, Sequence Length, Input Size)
        """
        # 1. LSTM 통과
        # out: 모든 시점의 출력값, (hn, cn): 마지막 시점의 은닉 상태 및 셀 상태
        out, (hn, cn) = self.lstm(x)
        
        # 2. 마지막 시점(Time Step)의 출력값만 추출하여 다음 층으로 전달
        # out[:, -1, :]의 형태: (Batch Size, Hidden Size)
        last_out = out[:, -1, :]
        
        # 3. 드롭아웃 적용
        last_out = self.dropout(last_out)
        
        # 4. 최종 출력 생성 (팩터 가중치)
        prediction = self.fc(last_out)
        
        return prediction

if __name__ == "__main__":
    # 모델 테스트 코드
    print("모델 테스트 중...")
    # 더미 모델 생성 (입력 피처 10개, 출력 팩터 3개)
    model = LSTMFactorPredictor(input_size=10, output_size=3)
    
    # 더미 입력 데이터 생성 (Batch: 32, Sequence: 20, Features: 10)
    test_input = torch.randn(32, 20, 10)
    
    # 예측 수행
    output = model(test_input)
    print(f"모델 출력 형태 (Batch, Output Size): {output.shape}")
