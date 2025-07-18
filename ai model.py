import cv2
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from keras.layers import TFSMLayer  # For handling TensorFlow SavedModel format

import utils.transport
import utils.session
# Load pre-trained object detection model (ensure it's in .h5 format or .keras format)
def load_detection_model(model_path):
    try:
        if model_path.endswith('.h5') or model_path.endswith('.keras'):
            # Load model using Keras' load_model for supported formats
            model = load_model(model_path)
        else:
            # For SavedModel format, load using TFSMLayer
            model = TFSMLayer(model_path, call_endpoint='serving_default')
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

# Process video feed and perform object detection
def process_video_feed(video_path, detection_model):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Perform object detection
        detections = perform_object_detection(frame, detection_model)
        
        # Draw detection results on the frame
        for detection in detections:
            x, y, w, h = detection['box']
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, detection['label'], (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Display the frame
        cv2.imshow('Traffic Feed', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

# Perform object detection on a frame
def perform_object_detection(frame, model):
    # Preprocess frame for model
    input_tensor = preprocess_frame_for_model(frame)
    
    # Predict using the model
    predictions = model.predict(input_tensor)
    
    # Process predictions (assuming output format is bounding box + label)
    detection_results = process_detections(predictions, frame)
    
    return detection_results

# Preprocess the frame for object detection model
def preprocess_frame_for_model(frame):
    # Adjust for your model's input size (example for YOLO model)
    input_size = (416, 416)
    frame_resized = cv2.resize(frame, input_size)
    input_tensor = np.expand_dims(frame_resized, axis=0) / 255.0
    return input_tensor

# Process the detection results (bounding boxes, labels)
def process_detections(predictions, frame):
    detection_results = []
    
    # Example: processing the predictions (this depends on the output format of your model)
    for pred in predictions:
        box = pred['box']  # Assuming this returns a bounding box [x, y, width, height]
        label = pred['label']  # Assuming this returns the class label
        detection_results.append({'box': box, 'label': label})
    
    return detection_results

# Traffic light controller class (simple example)
class TrafficLightController:
    def __init__(self):
        self.current_state = 'red'
    
    def change_light(self, new_state):
        self.current_state = new_state
        print(f"Traffic light changed to: {self.current_state}")

# Main function to run the system
def main():
    # Ensure you have the correct model paths
    detection_model_path = 'C:/Users/gunva/OneDrive/Documents/Desktop/sih ai model example/ml_model.h5'  # Ensure the model is in the correct format
    detection_model = load_detection_model(detection_model_path)
    
    if detection_model is None:
        print("Failed to load detection model. Exiting...")
        return

    # Initialize traffic light controller
    traffic_light_controller = TrafficLightController()
    
    # Process video feed
    video_path = 'C:/Users/gunva/OneDrive/Documents/Desktop/sih ai model example/WhatsApp Video 2024-09-05 at 10.32.27_8f82ade8.mp4'
    process_video_feed(video_path, detection_model)

if __name__ == '__main__':
    main()
