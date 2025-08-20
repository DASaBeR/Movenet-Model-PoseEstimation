import tensorflow as tf
import numpy as np
import cv2
import os
import requests

# Check GPU availability and configuration
print("TensorFlow version:", tf.__version__)
print("GPU available:", tf.config.list_physical_devices('GPU'))
if tf.config.list_physical_devices('GPU'):
    print("GPU device name:", tf.test.gpu_device_name())
    # Enable memory growth to avoid allocating all GPU memory at once
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)

# Simplified visualization function for real-time processing
def draw_prediction_on_image(image, keypoints_with_scores, confidence_threshold=0.3):
    """Draws the keypoint predictions on image in real-time."""
    height, width, _ = image.shape
    
    # Define edges (connections between keypoints)
    edges = [(0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6), (5, 7), (7, 9),
             (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13),
             (13, 15), (12, 14), (14, 16)]
    
    # Draw edges
    for edge in edges:
        if (keypoints_with_scores[0, 0, edge[0], 2] > confidence_threshold and 
            keypoints_with_scores[0, 0, edge[1], 2] > confidence_threshold):
            
            y1, x1 = keypoints_with_scores[0, 0, edge[0], 0:2]
            y2, x2 = keypoints_with_scores[0, 0, edge[1], 0:2]
            
            # Convert normalized coordinates to pixel coordinates
            x1_px = int(x1 * width)
            y1_px = int(y1 * height)
            x2_px = int(x2 * width)
            y2_px = int(y2 * height)
            
            # Choose color based on edge type
            color = (0, 255, 0)  # Green for most edges
            if edge == (5, 6) or edge == (11, 12):  # Body midline
                color = (0, 0, 255)  # Red for midline
            
            # Draw the line
            cv2.line(image, (x1_px, y1_px), (x2_px, y2_px), color, 2)
    
    # Draw keypoints
    for i in range(17):
        if keypoints_with_scores[0, 0, i, 2] > confidence_threshold:
            y, x = keypoints_with_scores[0, 0, i, 0:2]
            x_px = int(x * width)
            y_px = int(y * height)
            
            # Draw the keypoint
            cv2.circle(image, (x_px, y_px), 4, (255, 0, 0), -1)  # Blue circle
    
    return image

# Load the MoveNet Lightning F16 TFLite model
model_name = "movenet_lightning_f16"
input_size = 192

# Download the model if not exists
if not os.path.exists("movenet_lightning_f16.tflite"):
    print("Downloading MoveNet Lightning F16 TFLite model...")
    url = "https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/tflite/float16/4?lite-format=tflite"
    try:
        response = requests.get(url, timeout=30)
        with open("movenet_lightning_f16.tflite", "wb") as f:
            f.write(response.content)
        print("Model downloaded successfully!")
    except Exception as e:
        print(f"Error downloading model: {e}")
        exit(1)

# Initialize the TFLite interpreter
try:
    interpreter = tf.lite.Interpreter(model_path="movenet_lightning_f16.tflite")
    print("TFLite interpreter initialized successfully")
except Exception as e:
    print(f"Error initializing interpreter: {e}")
    exit(1)

interpreter.allocate_tensors()

def movenet(input_image):
    """Runs detection on an input image."""
    input_image = tf.cast(input_image, dtype=tf.uint8)
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    interpreter.set_tensor(input_details[0]['index'], input_image.numpy())
    interpreter.invoke()
    
    keypoints_with_scores = interpreter.get_tensor(output_details[0]['index'])
    return keypoints_with_scores

# Initialize webcam
cap = cv2.VideoCapture(0)

# Check if webcam opened successfully
if not cap.isOpened():
    print("Error: Could not open webcam")
    exit(1)

print("Starting real-time pose estimation. Press 'q' to quit...")

# Keypoint names for display
keypoint_names = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

# FPS calculation variables
fps = 0
frame_count = 0
start_time = cv2.getTickCount()

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame")
        break
    
    # Flip frame horizontally for mirror effect
    frame = cv2.flip(frame, 1)
    
    # Convert frame to RGB (MoveNet expects RGB)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Prepare input for MoveNet
    input_image = tf.expand_dims(rgb_frame, axis=0)
    input_image = tf.image.resize_with_pad(input_image, input_size, input_size)
    
    # Run inference
    try:
        keypoints_with_scores = movenet(input_image)
        
        # Draw pose estimation on frame
        output_frame = draw_prediction_on_image(frame.copy(), keypoints_with_scores)
        
        # Calculate FPS
        frame_count += 1
        if frame_count >= 10:
            end_time = cv2.getTickCount()
            time_elapsed = (end_time - start_time) / cv2.getTickFrequency()
            fps = frame_count / time_elapsed
            frame_count = 0
            start_time = end_time
        
        # Display FPS
        cv2.putText(output_frame, f"FPS: {fps:.1f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Display confidence of main keypoints
        confidences = []
        for i, name in enumerate(keypoint_names):
            conf = keypoints_with_scores[0, 0, i, 2]
            if conf > 0.3:  # Only show confident keypoints
                confidences.append(f"{name}: {conf:.2f}")
        
        # Show top 3 most confident keypoints
        for i, conf_text in enumerate(confidences[:3]):
            cv2.putText(output_frame, conf_text, (10, 70 + i * 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Display the resulting frame
        cv2.imshow('Real-time MoveNet Pose Estimation', output_frame)
        
    except Exception as e:
        print(f"Error during inference: {e}")
        cv2.imshow('Real-time MoveNet Pose Estimation', frame)
    
    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# When everything done, release the capture
cap.release()
cv2.destroyAllWindows()
print("Webcam released. Pose estimation stopped.")