import cv2
import mediapipe as mp 
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

#Setup Configuration
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands = 2)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    #Convert Image to RGB For Mediapipe
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data = frame)

    #Detect landmarks
    detection_result = detector.detect(mp_image)

    # 4. Draw the results (Simple version fo0r MVP)
    if detection_result.hand_landmarks:
        for hand_idx, landmarks in enumerate(detection_result.hand_landmarks):
            color = (0,255,0) if hand_idx == 0 else (255,0,0)  
            for landmark in landmarks:
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                cv2.circle(frame, (x,y), 5, color, -1)

    cv2.imshow("PSL MVP - Vision Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):  #Press q to exit
        break

cap.release()
cv2.destroyAllWindows()
