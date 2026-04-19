import sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import os
import cv2
import mediapipe as mp
from tensorflow.keras.models import load_model
from KeypointsExtraction import draw_landmarks, image_process, keypoint_extraction
import keyboard
import traceback

# Path to data and actions defined during training
PATH = os.path.join('data')
actions = np.array(os.listdir(PATH))

# Load the trained model
model = load_model("my_model_2D.h5")

# Initialize variables
sentence, keypoints, last_prediction = [], [], None
cooldown_frames, cooldown_threshold = 0, 20
skip_frames_after_hand_detected, skip_counter = 5, 0

# Confidence threshold for correct prediction
THRESHOLD = 0.90

# Open camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot access camera.")
    exit()

with mp.solutions.holistic.Holistic(
    min_detection_confidence=0.70,
    min_tracking_confidence=0.70
) as holistic:

    hand_present = False

    while True:
        try:
            ret, image = cap.read()

            # Skip bad frames instead of breaking
            if not ret or image is None:
                print("⚠ Invalid frame received — skipping.")
                continue

            # Process frame
            results = image_process(image, holistic)
            draw_landmarks(image, results)

            # Detect hands
            hand_detected = results.left_hand_landmarks or results.right_hand_landmarks

            if hand_detected:

                if not hand_present:
                    hand_present = True
                    skip_counter = skip_frames_after_hand_detected

                elif skip_counter > 0 :
                    skip_counter -= 1
                    continue

                # Extract keypoints
                kpts = keypoint_extraction(results)

                if kpts.shape != (126,):
                    print("⚠ Wrong keypoint shape detected — skipping")
                    continue

                keypoints.append(kpts)

                # Predict after 20 stable frames
                if len(keypoints) == 20 and cooldown_frames == 0:
                    try:
                        seq = np.array(keypoints)[np.newaxis, :, :]
                        prediction = model.predict(seq)

                        keypoints = []

                        # Confidence and index
                        confidence = np.max(prediction)
                        predicted_index = np.argmax(prediction)

                        # Reject unknown / wrong gestures
                        if confidence < THRESHOLD:
                            print("❌ Unknown gesture (confidence:", confidence, ")")
                            last_prediction = None

                        else:
                            predicted_action = actions[predicted_index]

                            if predicted_action != last_prediction:
                                sentence.append(predicted_action)
                                last_prediction = predicted_action
                                cooldown_frames = cooldown_threshold

                                print("✔ Recognized:", predicted_action,
                                      "(confidence:", confidence, ")")

                    except Exception as e:
                        print("Prediction error:", e)
                        traceback.print_exc()
                        keypoints = []
                        continue

            else:
                # No hands in frame
                hand_present = False
                keypoints = []

            # Reduce cooldown
            cooldown_frames = max(0, cooldown_frames - 1)

            # Limit display text length
            if len(sentence) > 7:
                sentence = sentence[-7:]

            # Reset everything on SPACE
            if keyboard.is_pressed(' '):
                sentence, keypoints, last_prediction = [], [], None

            # Capitalize first word
            if sentence:
                sentence[0] = sentence[0].capitalize()

            # Display text
            display_text = ' '.join(sentence)
            text_size = cv2.getTextSize(
                display_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2
            )[0]
            text_x = (image.shape[1] - text_size[0]) // 2

            cv2.putText(
                image, display_text, (text_x, 470),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (255, 255, 255), 2, cv2.LINE_AA
            )

            cv2.imshow('Real-time Sign Prediction', image)

            # Quit program
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        except Exception as e:
            print("Unexpected Error:", e)
            traceback.print_exc()
            continue

# Cleanup
cap.release()
cv2.destroyAllWindows()