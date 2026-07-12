import mediapipe as mp
import cv2
import time
from aux import calcAngle
import numpy as np

# Setting up MP for pose detection
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Setup the options for the Pose Landmarker
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='pose_landmarker_full.task'),
    running_mode=VisionRunningMode.VIDEO # Optimized for processing video frames
)

# Initialize the camera setup
#cap = cv2.VideoCapture(0) # 0 is usually the default Mac webcam
cap = cv2.VideoCapture("pVid3.mp4") # Practice video

count = 0
dir = 0

with PoseLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Ignoring empty camera frame.")
            continue

        # Convert the frame to MP's Image object format
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        
        # Calculate a timestamp in milliseconds (needed for VIDEO mode)
        frame_timestamp_ms = int(time.time() * 1000)

        # Detect hand landmarks from the frame
        detection_result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        #Getting the pose connections from MP
        POSE_CONNECTIONS = mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS

        reText = ""
        rightElbow = leftElbow = leftKnee = rightKnee = 0

        if detection_result.pose_landmarks:
            for pose_landmarks in detection_result.pose_landmarks:
                for connection in POSE_CONNECTIONS:
                    start_idx = connection.start
                    end_idx = connection.end
                    
                    # Get the two landmark points that form a line
                    start_lm = pose_landmarks[start_idx]
                    end_lm = pose_landmarks[end_idx]
                    
                    # Convert normalized coordinates to pixel locations
                    x1, y1 = int(start_lm.x * frame.shape[1]), int(start_lm.y * frame.shape[0])
                    x2, y2 = int(end_lm.x * frame.shape[1]), int(end_lm.y * frame.shape[0])
                    
                    # Draw a blue connection line
                    cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

                for landmark in pose_landmarks:
                    x = int(landmark.x * frame.shape[1])
                    y = int(landmark.y * frame.shape[0])
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
                
                # Now to determine if a push up is done we need to check a few things
                # We need to see if at the start the angle at the elbows 12,14,16 and 11,13,15 goes from roughly 0 to roughly 90
                # Both knees also should be straight.
                try:
                    # --- Elbows ---
                    rightElbow = calcAngle(
                        pose_landmarks[12], 
                        pose_landmarks[14], 
                        pose_landmarks[16]
                    ).__round__(0)
                    
                    leftElbow = calcAngle(
                        pose_landmarks[11], 
                        pose_landmarks[13], 
                        pose_landmarks[15]
                    ).__round__(0)

                    # --- Knees ---
                    rightKnee = calcAngle(
                        pose_landmarks[24], 
                        pose_landmarks[26], 
                        pose_landmarks[28]
                    ).__round__(0)
                    
                    leftKnee = calcAngle(
                        pose_landmarks[23], 
                        pose_landmarks[25], 
                        pose_landmarks[27]
                    ).__round__(0)

                    rightHip = calcAngle(
                        pose_landmarks[12], 
                        pose_landmarks[24], 
                        pose_landmarks[26]
                    ).__round__(0)
                    leftHip = calcAngle(
                        pose_landmarks[11], 
                        pose_landmarks[23], 
                        pose_landmarks[25]
                    ).__round__(0)
                    
                    # --- Text Output String ---
                    reText = (
                        f"R Elbow: {rightElbow}  L Elbow: {leftElbow} | "
                        f"R Knee: {rightKnee}  L Knee: {leftKnee}"
                        f"R Hip: {rightHip} L Hip: {leftHip}"
                    )
                    
                except Exception as e:
                    # Safe guard in case a landmark goes off screen
                    reText = ""

        avgKnees = (rightKnee+leftKnee)/2
        #print(avgKnees)
        avgElbows = (rightElbow+leftElbow)/2
        avgHip = (rightHip+leftHip)/2
        #print(avgHip)

        perElbows = np.interp(avgElbows,(110,155),(0,100))

        ###Count the number of full pushups up and down based on the perElbows
        #Incase of bad posture ignore the whole up and down motion
        #so maybe just reset dir to 0 as well?
        
        #Have some way to say something here after checking
        #Create a variable to toggle on and off the counting in case of bad posture.
        if not (150<=avgKnees<=200):
            print("Knees are bent")
        if not (160<=avgHip<=200):
            print("Hip is bent")
        #Check orientation somehow to ensure that hands are on the floor?
        #Like make sure that we are looking down kinda?
        #Avg of palm y coords< avg of hip y coords?
        if perElbows == 100:
            if dir == 0:
                count += 0.5
                dir = 1
        if perElbows == 0:
            if dir == 1:
                count += 0.5
                dir = 0

        cv2.putText(frame, str(reText), (100,350),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0))
        cv2.putText(frame, str(count), (100,400),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0))


        # Show the camera feed window
        cv2.imshow('Hand Tracking - Modern Tasks API', frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(10) & 0xFF == ord('q'):
            print("Count: " + str(count))
            break

