import cv2
import torch
from ultralytics import YOLO

# Load trained YOLO model
model = YOLO("best_yolov12.pt")  
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def process_mobile_detection(frame):
    results = model(frame, verbose=False)
    mobile_detected = False

    for result in results:
        for box in result.boxes:
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())

            if conf < 0.7 or cls != 0:  # Mobile class index is 0
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])  
            label = f"Mobile ({conf:.2f})"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            mobile_detected = True
    
    return frame, mobile_detected

def test_mobile_detection():
    """Test function for running mobile detection standalone"""
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
    
    if not cap.isOpened():
        print("Error: Cannot open camera!")
        return
    
    print("=== MOBILE DETECTION TEST ===")
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        result_frame, mobile_detected = process_mobile_detection(frame)
        
        # Display results
        status_text = "MOBILE DETECTED" if mobile_detected else "No Mobile Detected"
        status_color = (0, 0, 255) if mobile_detected else (0, 255, 0)
        
        cv2.putText(result_frame, status_text, (10, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2)
        cv2.putText(result_frame, "Press 'q' to quit", (10, result_frame.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        cv2.imshow('Mobile Detection', result_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_mobile_detection()
