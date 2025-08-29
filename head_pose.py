import cv2
import dlib
import numpy as np
import math
from collections import deque
import time

# Configuration
try:
    from config import get_config
    HEAD_POSE_CONFIG = get_config().get("head_pose")
except ImportError:
    # Fallback configuration
    HEAD_POSE_CONFIG = {
        'yaw_threshold': 15,
        'pitch_threshold_up': 12,
        'pitch_threshold_down': 10,     # More sensitive for down detection
        'roll_threshold': 8,
        'center_yaw_tolerance': 10,
        'center_pitch_tolerance': 8,    # Tighter center tolerance for pitch
        'center_roll_tolerance': 8,
        'calibration_frames': 20,
        'focal_length_multiplier': 1.2
    }

# Load face detector & landmarks predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# 3D model points for head pose estimation
model_points = np.array([
    (0.0, 0.0, 0.0),        # Nose tip
    (0.0, -40.0, -20.0),    # Chin
    (-25.0, 25.0, -15.0),   # Left eye
    (25.0, 25.0, -15.0),    # Right eye
    (-20.0, -15.0, -10.0),  # Left mouth corner
    (20.0, -15.0, -10.0)    # Right mouth corner
], dtype=np.float64)

def get_camera_matrix(face_width):
    """Get camera matrix based on face width - same as original code"""
    focal_length = face_width * HEAD_POSE_CONFIG['focal_length_multiplier']
    center_x = 320  # Assuming 640 width
    center_y = 240  # Assuming 480 height
    
    camera_matrix = np.array([
        [focal_length, 0, center_x],
        [0, focal_length, center_y],
        [0, 0, 1]
    ], dtype=np.float64)
    
    return camera_matrix

dist_coeffs = np.zeros((4, 1))

# Global variables for calibration (simplified)
calibration_values = []
calibrated_angles = None

def reset_calibration():
    """Reset calibration data - required by existing system"""
    global calibrated_angles, calibration_values
    calibrated_angles = None
    calibration_values.clear()
    print("Calibration reset")

def update_head_pose_config(new_config):
    """Update configuration - required by existing system"""
    global HEAD_POSE_CONFIG
    HEAD_POSE_CONFIG.update(new_config)
    print(f"Head pose config updated: {new_config}")

def get_head_pose_config():
    """Get current configuration - required by existing system"""
    return HEAD_POSE_CONFIG.copy()

def get_head_pose_angles(image_points, face_width):
    """Calculate head pose angles from facial landmarks"""
    camera_matrix = get_camera_matrix(face_width)
    
    success, rotation_vector, _ = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs
    )
    
    if not success:
        return None
    
    # Convert to rotation matrix then to Euler angles
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    
    # Extract angles
    sy = math.sqrt(rotation_matrix[0,0]**2 + rotation_matrix[1,0]**2)
    
    if sy > 1e-6:
        pitch = math.atan2(rotation_matrix[2,1], rotation_matrix[2,2])
        yaw = math.atan2(-rotation_matrix[2,0], sy)
        roll = math.atan2(rotation_matrix[1,0], rotation_matrix[0,0])
    else:
        pitch = math.atan2(-rotation_matrix[1,2], rotation_matrix[1,1])
        yaw = math.atan2(-rotation_matrix[2,0], sy)
        roll = 0
    
    # Convert to degrees
    pitch_deg = np.degrees(pitch)
    yaw_deg = np.degrees(yaw)
    roll_deg = np.degrees(roll)
    
    return pitch_deg, yaw_deg, roll_deg

def calibrate_neutral_position(angles):
    """Simplified calibration process"""
    global calibration_values, calibrated_angles
    
    calibration_values.append(angles)
    
    if len(calibration_values) >= HEAD_POSE_CONFIG['calibration_frames']:
        # Calculate median of calibration data
        pitch_values = [a[0] for a in calibration_values]
        yaw_values = [a[1] for a in calibration_values]
        roll_values = [a[2] for a in calibration_values]
        
        calibrated_pitch = np.median(pitch_values)
        calibrated_yaw = np.median(yaw_values)
        calibrated_roll = np.median(roll_values)
        
        calibrated_angles = (calibrated_pitch, calibrated_yaw, calibrated_roll)
        
        print(f"Calibration complete: Pitch={calibrated_pitch:.1f}, Yaw={calibrated_yaw:.1f}, Roll={calibrated_roll:.1f}")
        return calibrated_angles
    
    return None

def process_head_pose(frame, calibrated_angles_input=None):
    """Main function for head pose detection - compatible with existing system"""
    global calibrated_angles
    
    # Use provided calibrated angles if available
    if calibrated_angles_input is not None:
        calibrated_angles = calibrated_angles_input
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)
    head_direction = "Looking at Screen"
    
    for face in faces:
        landmarks = predictor(gray, face)
        
        # Calculate face width for dynamic camera matrix
        face_width = face.right() - face.left()
        
        # Extract key facial landmarks
        image_points = np.array([
            (landmarks.part(30).x, landmarks.part(30).y),  # Nose tip
            (landmarks.part(8).x, landmarks.part(8).y),    # Chin
            (landmarks.part(36).x, landmarks.part(36).y),  # Left eye corner
            (landmarks.part(45).x, landmarks.part(45).y),  # Right eye corner
            (landmarks.part(48).x, landmarks.part(48).y),  # Left mouth corner
            (landmarks.part(54).x, landmarks.part(54).y)   # Right mouth corner
        ], dtype=np.float64)

        # Get head pose angles with face width parameter
        angles = get_head_pose_angles(image_points, face_width)
        if angles is None:
            continue

        pitch, yaw, roll = angles
        
        # If not calibrated yet, perform calibration
        if calibrated_angles is None:
            result = calibrate_neutral_position((pitch, yaw, roll))
            if result is not None:
                return frame, result  # Return calibrated angles
            else:
                remaining = HEAD_POSE_CONFIG['calibration_frames'] - len(calibration_values)
                # cv2.putText(frame, f"Calibrating... {remaining} frames left", 
                #            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                # cv2.putText(frame, "Look straight at the screen!", 
                #            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                return frame, None

        # Use calibrated angles for detection
        pitch_offset, yaw_offset, roll_offset = calibrated_angles
        
        # Calculate relative angles
        rel_pitch = pitch - pitch_offset
        rel_yaw = yaw - yaw_offset
        rel_roll = roll - roll_offset
        
        # Get thresholds from config
        YAW_THRESHOLD = HEAD_POSE_CONFIG['yaw_threshold']
        PITCH_THRESHOLD_UP = HEAD_POSE_CONFIG['pitch_threshold_up']
        PITCH_THRESHOLD_DOWN = HEAD_POSE_CONFIG['pitch_threshold_down']
        ROLL_THRESHOLD = HEAD_POSE_CONFIG['roll_threshold']
        
        CENTER_YAW_TOLERANCE = HEAD_POSE_CONFIG['center_yaw_tolerance']
        CENTER_PITCH_TOLERANCE = HEAD_POSE_CONFIG['center_pitch_tolerance']
        CENTER_ROLL_TOLERANCE = HEAD_POSE_CONFIG['center_roll_tolerance']
        
        # Determine head direction
        if (abs(rel_yaw) <= CENTER_YAW_TOLERANCE and 
            abs(rel_pitch) <= CENTER_PITCH_TOLERANCE and 
            abs(rel_roll) <= CENTER_ROLL_TOLERANCE):
            head_direction = "Looking at Screen"
        elif rel_yaw < -YAW_THRESHOLD:
            head_direction = "Looking Left"
        elif rel_yaw > YAW_THRESHOLD:
            head_direction = "Looking Right"
        elif rel_pitch < -PITCH_THRESHOLD_UP:
            head_direction = "Looking Up"     # Negative pitch = head tilted up
        elif rel_pitch > PITCH_THRESHOLD_DOWN:
            head_direction = "Looking Down"   # Positive pitch = head tilted down
        elif abs(rel_roll) > ROLL_THRESHOLD:
            head_direction = "Looking at Screen"
        
        # # Display debug information
        # cv2.putText(frame, f"Direction: {head_direction}", 
        #            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if frame.shape[0] > 100:  # Only if frame is large enough
            cv2.putText(frame, f"Yaw: {rel_yaw:.1f} (±{YAW_THRESHOLD})", 
                       (10, frame.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Pitch: {rel_pitch:.1f} (±{PITCH_THRESHOLD_DOWN}/{PITCH_THRESHOLD_UP})", 
                       (10, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Roll: {rel_roll:.1f} (±{ROLL_THRESHOLD})", 
                       (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return frame, head_direction

def test_head_pose():
    """Test function for running head pose detection standalone"""
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
    
    if not cap.isOpened():
        print("Error: Cannot open camera!")
        return
    
    print("=== HEAD POSE DETECTION TEST ===")
    print("First, look straight at the camera for calibration")
    print("Press 'q' to quit, 'r' to recalibrate")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read from camera")
            break
        
        frame, result = process_head_pose(frame, None)
        
        if isinstance(result, tuple) and len(result) == 3:
            # Calibration complete
            print(f"Calibration completed: {result}")
            print("Starting head pose detection...")
            
            # Main detection loop
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame, direction = process_head_pose(frame, result)
                
                # Display results
                cv2.putText(frame, f"Direction: {direction}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(frame, "Press 'q' to quit, 'r' to recalibrate", (10, frame.shape[0] - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                cv2.imshow('Head Pose Detection', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    return
                elif key == ord('r'):
                    reset_calibration()
                    print("Recalibrating...")
                    break
        else:
            # Still calibrating
            cv2.putText(frame, "HEAD POSE CALIBRATION", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, "Look straight at the camera!", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            cv2.imshow('Head Pose Detection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                return

if __name__ == "__main__":
    test_head_pose()