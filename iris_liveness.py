import cv2
import numpy as np
import time

# Initialize video capture
cap = cv2.VideoCapture(0)

# Load pre-trained Haar Cascades for face and eye detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Track frames and blink timing
no_blink_frames = 0
last_blink_time = time.time()

def edge_density(eye_region):
    edges = cv2.Canny(eye_region, 50, 150)
    return (np.sum(edges > 0) / (eye_region.shape[0] * eye_region.shape[1])) * 100

def detect_blink(eye_region):
    global no_blink_frames, last_blink_time
    avg_brightness = np.mean(eye_region)
    is_blinking = avg_brightness < 50
    
    if is_blinking:
        last_blink_time = time.time()
        no_blink_frames = 0
    else:
        no_blink_frames += 1
    
    time_since_last_blink = time.time() - last_blink_time
    return is_blinking, time_since_last_blink

def detect_fake_iris(eye_region, threshold):
    global no_blink_frames
    
    laplacian = cv2.Laplacian(eye_region, cv2.CV_64F).var()
    edges = edge_density(eye_region)
    reflection = np.std(eye_region)
    is_blinking, time_since_last_blink = detect_blink(eye_region)
    
    if laplacian > threshold and edges > 10 and reflection < 15:
        return " Fake Iris Detected! (Smooth Texture)", (0, 0, 255)
    elif laplacian < threshold and edges < 10 and reflection > 15:
        return " Fake Iris Detected! (Glossy Printed Surface)", (0, 0, 255)
    elif time_since_last_blink > 40:
        return " Fake Iris Detected! (No Blinking for 8+ sec)", (0, 0, 255)
    else:
        return " Real Iris Detected!", (0, 255, 0)

def update_threshold(val):
    global threshold
    threshold = val

cv2.namedWindow("Iris Liveness Detection")
cv2.createTrackbar("Laplacian Threshold", "Iris Liveness Detection", 100, 300, update_threshold)
threshold = 100

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    result = "Analyzing..."
    color = (255, 255, 255)
    
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)  # Draw yellow face box
        face_region = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(face_region, 1.3, 5)
        
        for (ex, ey, ew, eh) in eyes[:2]:
            eye_region = face_region[ey:ey+eh, ex:ex+ew]
            if eye_region.size == 0:
                continue
            
            result, color = detect_fake_iris(eye_region, threshold)
            eye_center = (x + ex + ew // 2, y + ey + eh // 2)
            cv2.circle(frame, eye_center, 5, (0, 0, 255), -1)
    
    cv2.putText(frame, result, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imshow("Iris Liveness Detection", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
