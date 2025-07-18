import cv2
import numpy as np
from ultralytics import YOLO
from sort import *
import cvzone
import time

# Load the uploaded video
video_path = 'C:/Users/gunva/OneDrive/Documents/Desktop/sih ai model example/WhatsApp Video 2024-09-05 at 10.32.27_8f82ade8.mp4'
cap = cv2.VideoCapture(video_path)

# Load YOLO model (use a more accurate model if needed)
model = YOLO('yolov8s.pt')  # Change to yolov8s.pt or yolov8m.pt for better accuracy

# Load class names from the file
classnames = []
with open('classes.txt', 'r') as f:
    classnames = f.read().splitlines()

# Initialize the SORT tracker
tracker = Sort(max_age=20, min_hits=3)  # Adjust parameters if needed

# Set the detection line to cover the entire width of the resized frame
new_width = 640
new_height = 480
line = [0, int(new_height / 2), new_width, int(new_height / 2)]  # Line across the middle of the frame

# To keep track of vehicles that have crossed the line
crossed_ids = set()
vehicle_count = 0

# Confidence threshold for detection
confidence_threshold = 50  # Adjust based on your model and needs

# Define the codec and create a VideoWriter object to save output
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('output_video.avi', fourcc, 20.0 * 0.75, (new_width, new_height))  # Slowed down by 0.75x

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize the frame to the desired dimensions
    frame = cv2.resize(frame, (new_width, new_height))

    detections = np.empty((0, 5))
    result = model(frame, stream=1)
    for info in result:
        boxes = info.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            conf = box.conf[0] * 100  # Convert to percentage
            classindex = int(box.cls[0])
            objectdetect = classnames[classindex]

            if objectdetect in ['car', 'bus', 'truck'] and conf > confidence_threshold:
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                new_detections = np.array([x1, y1, x2, y2, conf])
                detections = np.vstack((detections, new_detections))

    track_result = tracker.update(detections)

    # Draw the detection line (only once)
    cv2.line(frame, (line[0], line[1]), (line[2], line[3]), (0, 255, 255), 20)  # Yellow line with thickness 20

    for results in track_result:
        x1, y1, x2, y2, id = results
        x1, y1, x2, y2, id = int(x1), int(y1), int(x2), int(y2), int(id)

        w, h = x2 - x1, y2 - y1
        cx, cy = x1 + w // 2, y1 + h // 2

        cv2.circle(frame, (cx, cy), 6, (0, 0, 255), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cvzone.putTextRect(frame, f'{id}', [x1 + 8, y1 - 12], thickness=2, scale=1.5)

        # Check if the vehicle is crossing the line
        if line[0] <= cx <= line[2] and line[1] - 20 < cy < line[1] + 20:
            if id not in crossed_ids:
                # Vehicle crosses the line
                crossed_ids.add(id)
                vehicle_count += 1
                # Change the crossing line color to red and increase its thickness
                cv2.line(frame, (line[0], line[1]), (line[2], line[3]), (0, 0, 255), 20)  # Red line with thickness 20

    # Display total vehicle count
    text = f'Total Vehicles = {vehicle_count}'
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.5
    font_thickness = 4
    text_color = (0, 255, 0)

    # Calculate text size
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, font_thickness)
    text_x = (frame.shape[1] - text_width) // 2
    text_y = text_height + 10  # Add some padding from the top

    cv2.putText(frame, text, (text_x, text_y), font, font_scale, text_color, font_thickness, cv2.LINE_AA)

    # Write the frame to the output video
    out.write(frame)

    # Slow down the frame rate to 0.75x speed by adding a delay
    time.sleep(0.03)  # Adjust delay to slow down video

# Release everything
cap.release()
out.release()
