import cv2
from collections import defaultdict

class Counter:
    def __init__(self, count_file="count.txt"):
        """
        Initializes the counter, loading the last known count from a file.

        Args:
            count_file (str): The file to store the count in.
        """
        self.count = 0
        self.track_history = defaultdict(list)
        self.count_file = count_file
        self._load_count()

    def _load_count(self):
        """Loads the count from the file."""
        try:
            with open(self.count_file, 'r') as f:
                self.count = int(f.read())
        except (FileNotFoundError, ValueError):
            self.count = 0

    def _save_count(self):
        """Saves the current count to the file."""
        with open(self.count_file, 'w') as f:
            f.write(str(self.count))

    def reset(self):
        """
        Resets the counter and tracked objects, and saves the reset state.
        """
        self.count = 0
        self.track_history.clear()
        self._save_count()

    def update(self, frame, results, detection_info=None):
        """
        Updates the counter and annotates the frame with tracking IDs and debug info.

        Args:
            frame: The current video frame.
            results: The detection results from the YOLO model.
            detection_info: Dictionary with detection statistics for debugging.

        Returns:
            The annotated frame.
        """
        height, width, _ = frame.shape
        line_x = width // 2

        # Draw the virtual line
        cv2.line(frame, (line_x, 0), (line_x, height), (0, 255, 0), 2)

        # Display debug information
        if detection_info:
            debug_text = f"Detections: {detection_info['total_detections']}"
            cv2.putText(frame, debug_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (139, 0, 0), 2)
            
            if detection_info['avg_confidence'] > 0:
                conf_text = f"Avg Conf: {detection_info['avg_confidence']:.2f}"
                cv2.putText(frame, conf_text, (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (139, 0, 0), 2)
            
            if detection_info['classes_detected']:
                classes_text = f"Classes: {', '.join(detection_info['classes_detected'][:3])}"
                cv2.putText(frame, classes_text, (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (139, 0, 0), 2)

        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xywh.cpu()
            track_ids = results[0].boxes.id.int().cpu().tolist()

            for box, track_id in zip(boxes, track_ids):
                x, y, w, h = box

                # Draw bounding box and ID
                cv2.rectangle(frame, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), (255, 0, 0), 2)
                cv2.putText(frame, f"ID: {track_id}", (int(x - w / 2), int(y - h / 2) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

                # Track the object's center point to determine crossing
                center_x = int(x)
                track = self.track_history[track_id]
                track.append(center_x)

                # Check for line crossing and update count
                if len(track) > 1:
                    count_changed = False
                    # Left to Right
                    if track[-2] < line_x and track[-1] >= line_x:
                        self.count += 1
                        count_changed = True
                    # Right to Left
                    elif track[-2] >= line_x and track[-1] < line_x:
                        if self.count > 0:
                            self.count -= 1
                            count_changed = True
                    
                    if count_changed:
                        self._save_count()
        
        # Overlay the count on the frame
        cv2.putText(frame, f"Count: {self.count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        return frame
