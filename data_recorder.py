#THIS FILE IS PART OF THE GAIT CHECKER IN REAL-TIME GAIT ANALYSIS PROGRAM
#THIS FILE IS PART OF THE GAIT CHECKER IN REAL-TIME GAIT ANALYSIS PROGRAM

import cv2
import mediapipe as mp
import numpy as np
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

def calculate_velocity(prev_pos, curr_pos, frame_time=1/30):
    # Расчет скорости смещения между кадрами
    if prev_pos is None:
        return 0.0
    return np.linalg.norm(np.array(curr_pos[:2]) - np.array(prev_pos[:2])) / frame_time

def record_data(cap):
    # Запись данных о движении
    joint_data = []
    prev_L, prev_R = None, None
    min_speed_threshold = 0.05
    frame_time = 1/30
    min_frames = 70
    max_frames = 120
    message_shown = False
    total_frames_processed = 0  # Счетчик всех обработанных кадров
    start_time = time.time()  # Начало записи

    print("🔴 Recording... Press 'f' to finish early after 70 frames.")
    activate_window('Camera')  # Активируем окно перед началом записи
    while len(joint_data) < max_frames:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to read frame from camera.")
            continue
        total_frames_processed += 1
        # Обработка каждого кадра MediaPipe
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image)
        # Преобразование обратно в BGR для отображения
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if results.pose_landmarks:
            # Наложение точек и линий на кадр
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            landmarks = results.pose_landmarks.landmark
            key_points = [landmarks[i] for i in [mp_pose.PoseLandmark.LEFT_HIP.value, mp_pose.PoseLandmark.RIGHT_HIP.value,
                                                 mp_pose.PoseLandmark.LEFT_KNEE.value, mp_pose.PoseLandmark.RIGHT_KNEE.value,
                                                 mp_pose.PoseLandmark.LEFT_ANKLE.value, mp_pose.PoseLandmark.RIGHT_ANKLE.value]]
            if all(lm.visibility > 0.5 for lm in key_points):
                L_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                           landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y,
                           landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].z]
                R_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                           landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y,
                           landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].z]
                speed = (calculate_velocity(prev_L, L_ankle, frame_time) + calculate_velocity(prev_R, R_ankle, frame_time)) / 2
                if speed > min_speed_threshold:
                    joint_data.append([[lm.x, lm.y, lm.z] for lm in landmarks])
                    # Вывод сообщения при достижении 90 кадров
                    if len(joint_data) >= min_frames and not message_shown:
                        print(f"✅ Reached {min_frames} frames. You can press 'f' to stop recording.")
                        message_shown = True
                prev_L, prev_R = L_ankle, R_ankle

        cv2.imshow('Camera', image)
        key = cv2.waitKey(1) & 0xFF  # Минимальная задержка для максимальной частоты кадров
        # ПРИМЕЧАНИЕ: Задержка 1 мс может привести к пропуску нажатий клавиш на слабых системах
        if key == ord('f') and len(joint_data) >= min_frames:
            print("✅ 'f' pressed. Stopping recording.")
            break
        if key == ord('q'):
            print("❌ 'q' pressed. Exiting.")
            cv2.destroyAllWindows()
            return None
        # Проверка, активно ли окно
        try:
            if cv2.getWindowProperty('Camera', cv2.WND_PROP_VISIBLE) < 1:
                print("❌ Camera window closed. Exiting.")
                cv2.destroyAllWindows()
                return None
        except cv2.error:
            print("❌ Camera window error. Exiting.")
            cv2.destroyAllWindows()
            return None

    end_time = time.time()
    total_time = end_time - start_time
    print(f"ℹ️ Recording took {total_time:.2f} seconds, processed {total_frames_processed} real frames, collected {len(joint_data)} valid frames.")

    if len(joint_data) < min_frames:
        print(f"❌ Слишком короткое видео, собрано менее 70 кадров (collected: {len(joint_data)}, processed: {total_frames_processed} real frames). Пожалуйста, перезапишите.")
        cv2.destroyAllWindows()
        return None
    print("✅ Recording complete.")
    cv2.destroyAllWindows()
    return joint_data