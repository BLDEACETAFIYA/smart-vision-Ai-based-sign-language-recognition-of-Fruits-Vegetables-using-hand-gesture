import numpy as np
import mediapipe as mp
import cv2

mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic

# Draw hand landmarks only
def draw_landmarks(image, results):
    mp_drawing.draw_landmarks(
        image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    mp_drawing.draw_landmarks(
        image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

# Preprocess image
def image_process(image, holistic):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = holistic.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return results

# Convert landmarks to flattened array
def lm_to_array(landmarks):
    return np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark]).flatten()

# MAIN FIX: Left-hand → Right-hand normalization
def keypoint_extraction(results):
    """
    Returns 126 features (21 landmarks × 3 coords × 2 hands)
    Hand-side fix:
    - If only right hand: use right hand
    - If only left hand: flip horizontally → treat as right hand
    - If both hands: keep them as-is
    """
    left = results.left_hand_landmarks
    right = results.right_hand_landmarks

    left_exists = left is not None
    right_exists = right is not None

    # CASE 1: Both hands present
    if left_exists and right_exists:
        lh = lm_to_array(left)
        rh = lm_to_array(right)
        return np.concatenate([lh, rh])

    # CASE 2: Only right hand
    if right_exists and not left_exists:
        lh = np.zeros(63)
        rh = lm_to_array(right)
        return np.concatenate([lh, rh])

    # CASE 3: Only left hand → mirror x → move to right-hand slot
    if left_exists and not right_exists:
        arr = lm_to_array(left).reshape(21, 3)
        arr[:, 0] = 1 - arr[:, 0]   # Mirror x-coordinate
        lh = np.zeros(63)
        rh = arr.flatten()
        return np.concatenate([lh, rh])

    # CASE 4: No hand detected
    return np.zeros(126)
