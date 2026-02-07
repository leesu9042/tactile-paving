# Python 베이스 이미지
FROM python:3.9-slim

# 작업 디렉토리 설정
WORKDIR /app

# 시스템 패키지 업데이트 및 필수 라이브러리 설치
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    libgstreamer1.0-0 \
    libgstreamer-plugins-base1.0-0 \
	&& pip install --no-cache-dir ultralytics==8.2.50 \

    && rm -rf /var/lib/apt/lists/*

# requirements.txt 복사 및 Python 패키지 설치
COPY requirements.txt /app/requirements.txt

# PyTorch CPU 버전 설치 (더 가벼움)
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# 나머지 패키지 설치
RUN pip install --no-cache-dir -r requirements.txt

# 애플리케이션 코드 복사
COPY main.py /app/main.py

# 모델 파일 복사 (빌드 시점에 포함)
COPY models/ /app/models/

# 볼륨 마운트 포인트 생성
RUN mkdir -p /app/frames /app/results

# 실행
CMD ["python", "-u", "main.py"]