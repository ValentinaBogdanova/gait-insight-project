# This module handles the camera initialization and joint detection for the gait analysis application for real-time video processing. It uses OpenCV and MediaPipe to capture video from a webcam, process the frames to detect human pose landmarks, and provide feedback on the detection status. The module is designed to be integrated into a larger gait analysis system, where it serves as the first step in capturing the necessary data for further analysis.

# This module handles the camera initialization and joint detection for the gait analysis application for real-time video processing. It uses OpenCV and MediaPipe to capture video from a webcam, process the frames to detect human pose landmarks, and provide feedback on the detection status. The module is designed to be integrated into a larger gait analysis system, where it serves as the first step in capturing the necessary data for further analysis.

import cv2
import mediapipe as mp
import time
import ctypes

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

def activate_window(window_name):
    hwnd = ctypes.windll.user32.FindWindowW(None, window_name)
    if hwnd:
        ctypes.windll.user32.SetForegroundWindow(hwnd)
        ctypes.windll.user32.BringWindowToTop(hwnd)
        print(f"✅ Window '{window_name}' activated.")
    else:
        print(f"⚠️ Could not find window '{window_name}'.")

def initialize_camera():
    # Попытка инициализации веб-камеры с индексом 1
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("⚠️ Unable to open camera with index 1. Trying index 0...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Unable to open camera with index 0. Please check your camera connection and ensure it’s not in use by another application.")
            exit()
    # Установка меньшего разрешения для снижения нагрузки
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    # Проверка, что камера готова
    for _ in range(5):  # Попытка 5 раз получить кадр
        ret, _ = cap.read()
        if ret:
            break
        time.sleep(0.5)  # Ждем 0.5 секунды между попытками
    else:
        print("❌ Failed to read from camera after 5 attempts. Please check your camera.")
        cap.release()
        exit()
    print("✅ Camera initialized.")
    print("📏 Please stand ~5–6 meters from the camera")
    print("🙆 Walk calmly toward the camera, facing forward")
    print("📷 Camera should be positioned at hip level")
    return cap

def detect_joints(cap, duration=20):
    # Попытка обнаружения суставов в течение 20 секунд
    start_time = time.time()
    process_frame = True  # Чередуем обработку MediaPipe
    activate_window('Camera')  # Активируем окно перед началом
    while time.time() - start_time < duration:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to read frame from camera. Retrying...")
            continue
        # Обработка MediaPipe только для каждого второго кадра
        if process_frame:
            # Преобразование изображения в RGB для MediaPipe
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image)
            # Преобразование обратно в BGR для отображения
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            if results.pose_landmarks:
                # Наложение точек и линий на кадр
                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                cv2.imshow('Camera', image)
                cv2.waitKey(50)  # Увеличенная задержка для плавного обновления
                print("✅ Joints detected.")
                return True
        else:
            image = frame
        process_frame = not process_frame  # Чередуем обработку
        cv2.imshow('Camera', image)
        if cv2.waitKey(50) & 0xFF == ord('q'):
            cv2.destroyAllWindows()
            return False
    print("❌ Unable to detect joints within 20 seconds.")
    cv2.destroyAllWindows()
    return False