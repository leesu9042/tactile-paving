import os
import time
import logging
import shutil
import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from typing import Tuple, List, Dict
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# 로깅 설정
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S')

class BrailleObstacleDetector:
    """점자블록과 장애물 겹침 탐지 시스템"""
    
    def __init__(self, unet_ckpt_path: str, yolo_model_path: str, iou_threshold=0.3):
        """
        Args:
            unet_ckpt_path: UNet 체크포인트 경로
            yolo_model_path: YOLO 모델 경로 (.pt 파일)
            iou_threshold: 겹침 판단 임계값 (기본 0.3 = 30%)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.iou_threshold = iou_threshold
        
        # ImageNet 정규화 파라미터
        self.IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        
        # UNet 모델 로드
        self.unet = self._load_unet(unet_ckpt_path)
        
        # YOLO 모델 로드
        self.yolo = self._load_yolo(yolo_model_path)
        
        logging.info(f"✓ 모델 로드 완료 (Device: {self.device})")
    
    def _load_unet(self, ckpt_path: str):
        """UNet 모델 로드"""
        model = smp.Unet(
            "resnet34", 
            encoder_weights=None, 
            in_channels=3, 
            classes=1
        ).to(self.device).eval()
        
        # 체크포인트 로드 (weights_only=False로 명시)
        sd = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        sd = sd.get("model", sd.get("state_dict", sd))
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        model.load_state_dict(sd, strict=True)
        
        logging.info("✓ UNet 모델 로드 완료")
        return model
    
    def _load_yolo(self, model_path: str):
        """YOLO 모델 로드 (YOLOv8 전용)"""
        try:
            from ultralytics import YOLO
            
            # YOLOv8 모델 로드
            logging.info("YOLOv8 모델 로딩 중...")
            model = YOLO(model_path, task='detect')
            
            self.yolo_version = 'v8'
            logging.info("✓ YOLO 모델 로드 완료 (YOLOv8)")
            
            # 클래스 정보 출력
            if hasattr(model, 'names'):
                logging.info(f"   클래스 개수: {len(model.names)}")
                logging.info(f"   클래스 목록: {model.names}")
            
            return model
            
        except Exception as e:
            logging.error(f"❌ YOLOv8 로드 실패: {e}")
            logging.error(f"   모델 경로: {model_path}")
            
            # 모델 파일 존재 확인
            import os
            if not os.path.exists(model_path):
                raise Exception(f"모델 파일이 존재하지 않습니다: {model_path}")
            
            raise Exception(f"YOLO 모델을 로드할 수 없습니다: {e}")
    
    def preprocess_for_unet(self, img_bgr: np.ndarray, size=512) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """UNet 입력을 위한 전처리"""
        H, W = img_bgr.shape[:2]
        
        # BGR -> RGB 변환
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # 리사이즈
        img_res = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
        
        # 정규화
        img_f = img_res.astype(np.float32) / 255.0
        img_n = (img_f - self.IMAGENET_MEAN) / self.IMAGENET_STD
        
        # 텐서 변환 (1, 3, size, size)
        ten = torch.from_numpy(img_n.transpose(2, 0, 1)).unsqueeze(0).float()
        ten = ten.to(self.device)
        
        return ten, (H, W)
    
    def get_braille_mask(self, img_bgr: np.ndarray) -> np.ndarray:
        """UNet으로 점자블록 영역 segmentation"""
        # 전처리
        x, (H, W) = self.preprocess_for_unet(img_bgr, size=512)
        
        # 추론
        with torch.no_grad():
            logits = self.unet(x)  # (1, 1, 512, 512)
            prob = torch.sigmoid(logits)  # 0~1 확률
            mask = (prob > 0.5).float()  # 이진 마스크
        
        # 원본 크기로 복원
        mask_np = mask.squeeze().cpu().numpy()  # (512, 512)
        mask_resized = cv2.resize(mask_np, (W, H), interpolation=cv2.INTER_LINEAR)
        mask_binary = (mask_resized > 0.5).astype(np.uint8)
        
        return mask_binary
    
    def get_obstacle_boxes(self, img_bgr: np.ndarray) -> List[Dict]:
        """YOLO로 장애물 bounding box 탐지"""
        # RGB 변환 (YOLO는 RGB 입력)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # YOLO 추론
        results = self.yolo(img_rgb)
        
        obstacles = []
        
        # YOLOv5 결과 처리
        if hasattr(results, 'xyxy'):
            for det in results.xyxy[0]:  # (x1, y1, x2, y2, conf, cls)
                x1, y1, x2, y2, conf, cls = det.cpu().numpy()
                cls_id = int(cls)
                cls_name = self.yolo.names[cls_id] if hasattr(self.yolo, 'names') else str(cls_id)
                
                obstacles.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(conf),
                    'class': cls_id,
                    'class_name': cls_name
                })
        
        # YOLOv8 결과 처리
        elif hasattr(results[0], 'boxes'):
            boxes = results[0].boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                cls_id = int(box.cls[0].cpu().numpy())
                cls_name = self.yolo.names[cls_id] if hasattr(self.yolo, 'names') else str(cls_id)
                
                obstacles.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(conf),
                    'class': cls_id,
                    'class_name': cls_name
                })
        
        return obstacles
    
    def calculate_iou(self, mask: np.ndarray, bbox: List[int]) -> float:
        """점자블록 마스크와 bounding box의 IoU 계산"""
        x1, y1, x2, y2 = bbox
        h, w = mask.shape
        
        # 경계 체크
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        # bbox 영역의 마스크 생성
        bbox_mask = np.zeros_like(mask)
        bbox_mask[y1:y2, x1:x2] = 1
        
        # Intersection과 Union 계산
        intersection = np.logical_and(mask, bbox_mask).sum()
        union = np.logical_or(mask, bbox_mask).sum()
        
        if union == 0:
            return 0.0
        
        iou = intersection / union
        return float(iou)
    
    def detect_obstacles_on_braille(self, img_path: str, output_dir: str) -> Dict:
        """
        점자블록 위 장애물 탐지
        
        Args:
            img_path: 입력 이미지 경로
            output_dir: 결과 저장 디렉토리
            
        Returns:
            Dict: 탐지 결과
        """
        # 이미지 로드
        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            logging.error(f"이미지 로드 실패: {img_path}")
            return None
        
        filename = os.path.basename(img_path)
        logging.info(f"📸 Processing: {filename}")
        
        # 1. 점자블록 segmentation
        braille_mask = self.get_braille_mask(img_bgr)
        braille_area = braille_mask.sum()
        logging.info(f"   → 점자블록 영역: {braille_area} 픽셀")
        
        # 2. 장애물 detection
        obstacles = self.get_obstacle_boxes(img_bgr)
        logging.info(f"   → 탐지된 객체: {len(obstacles)}개")
        
        # 3. 겹침 검사
        detected_obstacles = []
        for i, obs in enumerate(obstacles):
            x1, y1, x2, y2 = obs['bbox']
            h, w = braille_mask.shape
            
            # 경계 보정
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            # BBox 영역 안에 있는 점자 픽셀 확인
            bbox_mask = braille_mask[y1:y2, x1:x2]
            braille_pixels = bbox_mask.sum()
            
            if braille_pixels > 0:  # 한 픽셀이라도 겹치면 위험
                obs['on_braille'] = True
                detected_obstacles.append(obs)
                logging.warning(
                    f"⚠️ 위험! 장애물 {i+1}: {obs['class_name']} | 점자블록 위에 존재"
                )
            else:
                obs['on_braille'] = False
                logging.info(
                    f"✔ 안전! 객체 {i+1}: {obs['class_name']} | 점자블록과 겹침 없음"
                )


        
        # 4. 시각화
        vis_img = self.visualize_results(
            img_bgr, braille_mask, obstacles, detected_obstacles
        )
        
        # 5. 결과 저장
        os.makedirs(output_dir, exist_ok=True)
        
        base_name = os.path.splitext(filename)[0]
        output_path = os.path.join(output_dir, f"{base_name}_result.jpg")
        mask_path = os.path.join(output_dir, f"{base_name}_mask.png")
        
        cv2.imwrite(output_path, vis_img)
        cv2.imwrite(mask_path, braille_mask * 255)
        
        logging.info(f"   ✅ 결과 저장: {output_path}")
        
        result = {
            'filename': filename,
            'has_obstacle': len(detected_obstacles) > 0,
            'obstacle_count': len(detected_obstacles),
            'all_objects': len(obstacles),
            'obstacles': detected_obstacles,
            'output_path': output_path
        }
        
        return result
    
    def visualize_results(self, img_bgr: np.ndarray, mask: np.ndarray, 
                         all_obstacles: List[Dict], 
                         detected_obstacles: List[Dict]) -> np.ndarray:
        """결과 시각화"""
        vis = img_bgr.copy()
        
        # 점자블록 영역 표시 (초록색 반투명)
        mask_colored = np.zeros_like(vis)
        mask_colored[mask > 0] = [0, 255, 0]  # 초록색
        vis = cv2.addWeighted(vis, 0.7, mask_colored, 0.3, 0)
        
        # 위험 장애물 bbox ID 세트
        danger_ids = [id(obs) for obs in detected_obstacles]
        
        for obs in all_obstacles:
            x1, y1, x2, y2 = obs['bbox']

            if obs.get('on_braille', False):
                # 점자블록 위 장애물 (빨간색, 굵게)
                color = (0, 0, 255)
                thickness = 3
                label = f"{obs['class_name']} ⚠ ON BRAILLE"
            else:
                # 일반 객체 (회색)
                color = (128, 128, 128)
                thickness = 2
                label = f"{obs['class_name']}"

            
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
            
            # 라벨 배경
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(vis, (x1, y1-th-6), (x1+tw+4, y1), color, -1)
            
            # 라벨 텍스트
            cv2.putText(vis, label, (x1+2, y1-3), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # 상단에 결과 요약
        summary = f"Objects: {len(all_obstacles)} | Obstacles: {len(detected_obstacles)}"
        cv2.rectangle(vis, (10, 10), (10 + len(summary)*10, 40), (0, 0, 0), -1)
        cv2.putText(vis, summary, (15, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return vis


class DetectionFrameWatcher(FileSystemEventHandler):
    """
    파일 시스템 이벤트를 처리하고 장애물 탐지를 실행하는 핸들러 클래스
    """
    def __init__(self, detector: BrailleObstacleDetector, output_dir: str):
        self.detector = detector
        self.output_dir = output_dir
    
    def on_created(self, event):
        # 폴더는 무시
        if event.is_directory:
            return
        
        # .jpg 파일만 처리
        if event.src_path.endswith('.jpg'):
            filename = os.path.basename(event.src_path)
            logging.info(f"🆕 New file detected: {filename}")
            
            # 파일이 완전히 쓰여질 때까지 잠시 대기
            time.sleep(0.5)
            
            # 장애물 탐지 실행
            try:
                result = self.detector.detect_obstacles_on_braille(
                    event.src_path, 
                    self.output_dir
                )
                
                if result and result['has_obstacle']:
                    logging.warning(f" ALERT: {result['obstacle_count']} 장애물 발견!")
                
            except Exception as e:
                logging.error(f"❌ 처리 중 오류: {e}")


def cleanup_folder(folder_path):
    """
    감시 폴더 내의 모든 파일과 폴더를 삭제합니다.
    """
    if not os.path.exists(folder_path):
        logging.info(f"Folder does not exist yet: {folder_path}")
        return
        
    logging.info(f"🧹 Cleaning up folder: {folder_path}")
    
    for item in os.listdir(folder_path):
        item_path = os.path.join(folder_path, item)
        try:
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.unlink(item_path)
                logging.debug(f"Deleted file: {item_path}")
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)
                logging.debug(f"Deleted directory: {item_path}")
        except Exception as e:
            logging.error(f"Error while deleting {item_path}: {e}")
            
    logging.info("Cleanup complete.")


def main():
    # ===== 설정 =====
    WATCH_FOLDER = '/app/frames'           # shared-frames 볼륨 마운트
    OUTPUT_FOLDER = '/app/results'          # 결과 저장 폴더
    UNET_CKPT = '/app/models/unet_resnet34_fold3_best.pt'
    YOLO_MODEL = '/app/models/yolov8n.pt'
    IOU_THRESHOLD = 0.3
    
    # ===== 1. 폴더 정리 및 생성 =====
    cleanup_folder(WATCH_FOLDER)
    cleanup_folder(OUTPUT_FOLDER)
    os.makedirs(WATCH_FOLDER, exist_ok=True)
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    # ===== 2. 탐지 모델 초기화 =====
    logging.info("=" * 60)
    logging.info("점자블록-장애물 탐지 시스템 초기화")
    logging.info("=" * 60)
    
    try:
        detector = BrailleObstacleDetector(
            unet_ckpt_path=UNET_CKPT,
            yolo_model_path=YOLO_MODEL,
            iou_threshold=IOU_THRESHOLD
        )
    except Exception as e:
        logging.error(f" 모델 로드 실패: {e}")
        return
    
    # ===== 3. 파일 감시 시작 =====
    logging.info("=" * 60)
    logging.info(f"🎬 Start watching folder: {WATCH_FOLDER}")
    logging.info(f"📁 Results will be saved to: {OUTPUT_FOLDER}")
    logging.info("=" * 60)
    
    event_handler = DetectionFrameWatcher(detector, OUTPUT_FOLDER)
    observer = Observer()
    observer.schedule(event_handler, path=WATCH_FOLDER, recursive=False)
    observer.start()
    
    try:
        # 메인 스레드가 observer가 동작하는 동안 대기
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
        logging.info("🛑 Program terminated by user.")
    
    observer.join()


if __name__ == "__main__":
    main()