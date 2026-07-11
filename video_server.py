from flask import Flask, Response
import cv2
import time
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Open video file or camera
video = cv2.VideoCapture("./Dataset/videos/video_4.mp4")
# video = cv2.VideoCapture(0)  # Webcam

def generate_frames():
    while True:
        success, frame = video.read()

        if not success:
            video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        ret, buffer = cv2.imencode('.jpg', frame)

        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            frame_bytes +
            b'\r\n'
        )
        
        # Delay between frames
        time.sleep(0.1)  # 10 FPS

@app.route('/video-feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True)