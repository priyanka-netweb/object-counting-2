#!/usr/bin/env python3
"""
Test script to verify detection improvements and troubleshoot issues.
"""

import cv2
import numpy as np
from detector import Detector

def test_detection():
    """Test detection with different parameters."""
    
    # Initialize detector with different models
    print("Testing detection with different models...")
    
    # Test with yolov8s.pt (more accurate)
    detector_s = Detector(model_name="yolov8s.pt", conf_threshold=0.5, iou_threshold=0.45)
    print(f"✓ YOLOv8s model loaded")
    
    # Test with yolov8n.pt (faster but less accurate)
    detector_n = Detector(model_name="yolov8n.pt", conf_threshold=0.5, iou_threshold=0.45)
    print(f"✓ YOLOv8n model loaded")
    
    # Test camera
    print("\nTesting camera...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Could not open camera")
        return
    
    print("✓ Camera opened successfully")
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("✓ Camera properties set")
    
    # Test frame capture
    ret, frame = cap.read()
    if not ret:
        print("❌ Error: Could not read frame from camera")
        cap.release()
        return
    
    print(f"✓ Frame captured: {frame.shape}")
    
    # Test detection
    print("\nTesting detection...")
    
    # Test with YOLOv8s
    results_s = detector_s.model(frame, conf=0.5, iou=0.45)
    info_s = detector_s.get_detection_info(results_s)
    print(f"YOLOv8s detections: {info_s['total_detections']}, avg confidence: {info_s['avg_confidence']:.2f}")
    
    # Test with YOLOv8n
    results_n = detector_n.model(frame, conf=0.5, iou=0.45)
    info_n = detector_n.get_detection_info(results_n)
    print(f"YOLOv8n detections: {info_n['total_detections']}, avg confidence: {info_n['avg_confidence']:.2f}")
    
    # Test preprocessing
    print("\nTesting frame preprocessing...")
    processed_frame = detector_s.preprocess_frame(frame)
    print(f"✓ Frame preprocessing completed")
    
    # Test detection on processed frame
    results_processed = detector_s.model(processed_frame, conf=0.5, iou=0.45)
    info_processed = detector_s.get_detection_info(results_processed)
    print(f"Processed frame detections: {info_processed['total_detections']}, avg confidence: {info_processed['avg_confidence']:.2f}")
    
    cap.release()
    print("\n✓ All tests completed successfully!")
    
    # Recommendations
    print("\n" + "="*50)
    print("RECOMMENDATIONS FOR BETTER DETECTION:")
    print("="*50)
    print("1. Use YOLOv8s.pt instead of yolov8n.pt (more accurate)")
    print("2. Adjust confidence threshold (0.3-0.7 recommended)")
    print("3. Adjust IoU threshold (0.3-0.6 recommended)")
    print("4. Ensure good lighting conditions")
    print("5. Keep objects at reasonable distance from camera")
    print("6. Use the web interface controls to fine-tune parameters")
    print("="*50)

if __name__ == "__main__":
    test_detection() 