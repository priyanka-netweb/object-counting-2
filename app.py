from flask import Flask, render_template, Response, jsonify
import cv2
from detector import Detector
from counter import Counter

app = Flask(__name__)

# Initialize with better parameters
detector = Detector(model_name="yolov8s.pt", conf_threshold=0.5, iou_threshold=0.45)
counter = Counter()

# Global variable to hold the camera object
camera = None

def get_camera():
    global camera
    if camera is None:
        camera = cv2.VideoCapture(0)
        # Set camera properties for better quality
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 30)
        camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    return camera

def generate_frames():
    """
    Generates annotated video frames for streaming.
    """
    video_capture = get_camera()

    # Get all class IDs except for 'person'
    person_class_id = -1
    for class_id, class_name in detector.model.names.items():
        if class_name == 'person':
            person_class_id = class_id
            break
    
    all_classes_except_person = list(detector.model.names.keys())
    if person_class_id != -1:
        all_classes_except_person.remove(person_class_id)

    while True:
        success, frame = video_capture.read()
        if not success:
            break
        
        frame = cv2.flip(frame, 1)
        
        # Track all objects except persons with improved detection
        results = detector.model.track(
            frame, 
            persist=True, 
            tracker="bytetrack.yaml", 
            classes=all_classes_except_person,
            conf=detector.conf_threshold,
            iou=detector.iou_threshold
        )

        # Get detection info for debugging
        detection_info = detector.get_detection_info(results)
        
        # counter.update now handles all drawing: boxes, IDs, line, and count
        annotated_frame = counter.update(frame, results, detection_info)

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n' 
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    """
    Renders the main page.
    """
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """
    Provides the video stream.
    """
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/count')
def get_count():
    """
    Returns the current count as JSON.
    """
    return jsonify(count=counter.count)

@app.route('/detection_stats')
def get_detection_stats():
    """
    Returns current detection statistics and parameters.
    """
    return jsonify({
        "conf_threshold": detector.conf_threshold,
        "iou_threshold": detector.iou_threshold,
        "model_name": "yolov8s.pt"
    })

@app.route('/adjust_detection', methods=['POST'])
def adjust_detection():
    """
    Adjusts detection parameters dynamically.
    """
    from flask import request
    data = request.get_json()
    
    if 'conf_threshold' in data:
        detector.conf_threshold = float(data['conf_threshold'])
    if 'iou_threshold' in data:
        detector.iou_threshold = float(data['iou_threshold'])
    
    return jsonify(success=True, 
                   conf_threshold=detector.conf_threshold,
                   iou_threshold=detector.iou_threshold)

@app.route('/reset', methods=['POST'])
def reset_count():
    """
    Resets the counter.
    """
    counter.reset()
    return jsonify(success=True)

if __name__ == '__main__':
    app.run(debug=True)
