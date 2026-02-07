# 점자블록 장애물 탐지 시스템  
(Docker 기반 RTMP 스트리밍 & 실시간 AI 분석)

## 📌 프로젝트 개요
본 프로젝트는 **시각장애인의 보행 안전을 향상시키기 위한 점자블록(보도블록) 위 장애물 탐지 시스템**입니다.

RTMP 기반 실시간 영상 스트리밍을 입력으로 받아,  
NGINX RTMP 서버에서 프레임을 생성하고 Docker 공유 볼륨을 통해 AI 서버로 전달하여  
**점자블록 영역과 장애물의 겹침 여부를 실시간으로 분석**합니다.

---

## 🔧 Tech Stack

Docker / Docker Compose

NGINX RTMP

Python

PyTorch

YOLOv8 (Ultralytics)

OpenCV



---


## 구성 요소 설명
- **RTMP 서버**
  - 실시간 영상 스트림 수신
  - 프레임 단위 이미지 생성
- **Docker 공유 볼륨**
  - 컨테이너 간 프레임 데이터 공유
- **AI 서버**
  - UNet 기반 점자블록 segmentation
  - YOLOv8 기반 장애물 detection
  - 점자블록 영역과 장애물 bounding box의 겹침 분석
---


## 📚 참고 논문

본 프로젝트는 점자블록 탐지 문제를 이해하기 위해 아래 논문을 참고하였습니다.

- Takano, T., Nakane, T., Yu, J., Zhang, C.,  
  *Tactile Paving Detection and Tracking Using Tenji10K Dataset*,  
  IEEJ Transactions on Electrical and Electronic Engineering, 2024.  
  DOI: https://doi.org/10.1002/tee.24123
