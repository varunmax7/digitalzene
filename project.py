from flask import Flask, render_template, Response, request, jsonify
import cv2
from ultralytics import YOLO
import threading

app = Flask(__name__)

# Initialize YOLOv8 model
model = YOLO("yolov8n.pt")
CONFIDENCE_THRESHOLD = 0.5
current_camera = 0
camera_lock = threading.Lock()

def get_available_cameras(max_test=5):
    """Detect available cameras with threading support"""
    cameras = []
    for i in range(max_test):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            cameras.append(i)
            cap.release()
    return cameras

def detect_objects(frame):
    """Run object detection and return annotated frame"""
    results = model.track(frame, persist=True, verbose=False)
    for result in results:
        for box, score, label, track_id in zip(
            result.boxes.xyxy,
            result.boxes.conf,
            result.boxes.cls,
            result.boxes.id.int().tolist() if result.boxes.id is not None else []
        ):
            if score > CONFIDENCE_THRESHOLD:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label_text = f"{model.names[int(label)]} {track_id if 'track_id' in locals() else ''}: {score:.2f}"
                cv2.putText(frame, label_text, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return frame

def generate_frames(camera_index):
    """Video streaming generator function with thread-safe camera access"""
    global current_camera
    with camera_lock:
        cap = cv2.VideoCapture(camera_index)
        current_camera = camera_index

    while True:
        with camera_lock:
            if not cap.isOpened():
                cap = cv2.VideoCapture(current_camera)
            success, frame = cap.read()

        if not success:
            break

        frame = detect_objects(frame)
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    cameras = get_available_cameras()
    return render_template('index.html', cameras=cameras)

@app.route('/video_feed/<int:camera_index>')
def video_feed(camera_index):
    return Response(generate_frames(camera_index),
                  mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/set_confidence', methods=['POST'])
def set_confidence():
    global CONFIDENCE_THRESHOLD
    CONFIDENCE_THRESHOLD = float(request.json['threshold'])
    return jsonify(success=True)

@app.route('/get_detected_objects')
def get_detected_objects():
    """Return currently detected objects (for API)"""
    cap = cv2.VideoCapture(current_camera)
    success, frame = cap.read()
    if success:
        results = model(frame)
        objects = []
        for result in results:
            for box, score, label in zip(
                result.boxes.xyxy,
                result.boxes.conf,
                result.boxes.cls
            ):
                if score > CONFIDENCE_THRESHOLD:
                    objects.append({
                        'label': model.names[int(label)],
                        'confidence': float(score),
                        'position': box.tolist()
                    })
        return jsonify(objects)
    return jsonify([])

if __name__ == '__main__':
    print("Available cameras:", get_available_cameras())
    app.run(host='0.0.0.0', port=5000, threaded=True)