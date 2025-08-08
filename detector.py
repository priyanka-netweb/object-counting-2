import cv2
import numpy as np
from ultralytics import YOLO

class Detector:
    def __init__(self, model_name="yolov8n.pt", conf_threshold=0.5, iou_threshold=0.45):
        """
        Initializes the detector with a YOLO model and improved parameters.
        
        Args:
            model_name (str): The name of the YOLO model file (yolov8s.pt is more accurate than yolov8n.pt).
            conf_threshold (float): Confidence threshold for detections (0.0 to 1.0).
            iou_threshold (float): IoU threshold for non-maximum suppression.
        """
        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # Enable verbose mode for debugging
        self.model.verbose = False

    def preprocess_frame(self, frame):
        """
        Preprocesses the frame to improve detection quality.
        
        Args:
            frame: Input frame from camera.
            
        Returns:
            Preprocessed frame.
        """
        # Convert to RGB (YOLO expects RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Enhance contrast and brightness
        lab = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        
        # Merge channels and convert back to BGR
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return enhanced

    def detect(self, frame, classes=None):
        """
        Performs object detection on a single frame with improved parameters.

        Args:
            frame: The input frame from the webcam.
            classes: List of class IDs to detect (None for all classes).

        Returns:
            The detection results from the YOLO model.
        """
        # Preprocess the frame
        processed_frame = self.preprocess_frame(frame)
        
        # Run detection with improved parameters
        results = self.model(
            processed_frame, 
            stream=True,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=classes,
            verbose=False
        )
        
        return results

    def get_detection_info(self, results):
        """
        Extracts debugging information from detection results.
        
        Args:
            results: Detection results from YOLO.
            
        Returns:
            Dictionary with detection statistics.
        """
        if not results or len(results) == 0:
            return {"total_detections": 0, "classes_detected": [], "avg_confidence": 0}
        
        result = results[0]
        if result.boxes is None:
            return {"total_detections": 0, "classes_detected": [], "avg_confidence": 0}
        
        boxes = result.boxes
        total_detections = len(boxes)
        
        if total_detections == 0:
            return {"total_detections": 0, "classes_detected": [], "avg_confidence": 0}
        
        # Get class names and confidences
        class_ids = boxes.cls.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        
        classes_detected = [self.model.names[int(cid)] for cid in class_ids]
        avg_confidence = float(np.mean(confidences))
        
        return {
            "total_detections": total_detections,
            "classes_detected": classes_detected,
            "avg_confidence": avg_confidence,
            "confidences": confidences.tolist()
        }
