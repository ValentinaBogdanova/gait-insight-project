#THIS FILE IS A COPY OF gait_analysis.py MADE FOR REAL-TIME ANALYSIS


import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import find_peaks, savgol_filter

# Индексы ключевых точек MediaPipe
NOSE = mp.solutions.pose.PoseLandmark.NOSE.value
LEFT_HIP = mp.solutions.pose.PoseLandmark.LEFT_HIP.value
LEFT_KNEE = mp.solutions.pose.PoseLandmark.LEFT_KNEE.value
LEFT_ANKLE = mp.solutions.pose.PoseLandmark.LEFT_ANKLE.value
LEFT_FOOT_INDEX = mp.solutions.pose.PoseLandmark.LEFT_FOOT_INDEX.value
LEFT_SHOULDER = mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value
RIGHT_HIP = mp.solutions.pose.PoseLandmark.RIGHT_HIP.value
RIGHT_KNEE = mp.solutions.pose.PoseLandmark.RIGHT_KNEE.value
RIGHT_ANKLE = mp.solutions.pose.PoseLandmark.RIGHT_ANKLE.value
RIGHT_FOOT_INDEX = mp.solutions.pose.PoseLandmark.RIGHT_FOOT_INDEX.value
RIGHT_SHOULDER = mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER.value

FRAME_TIME = 1/30  # секунды на кадр
MIN_SPEED_THRESHOLD = 0.05
MIN_FRAMES = 30
MIN_WALKING_FRAMES = 15  # Минимальное количество кадров с движением
MIN_DURATION_SECONDS = 2.0  # Минимальная длительность видео
MIN_VISIBILITY_THRESHOLD = 0.5  # Минимальная видимость ключевых точек

# Минимальные требования в виде строки
MINIMUM_REQUIREMENTS = (
    "Кадры с данными суставов >= 30; Кадры с движением >= 15; Пропорция кадров >= 0.6; "
    "Минимальная скорость: 0.05; Длительность видео >= 2.0 секунд"
)

# Вспомогательные функции
def calculate_angle(a, b, c):
    a, b, c = np.array(a[:2]), np.array(b[:2]), np.array(c[:2])
    cosine = np.dot(a-b, c-b) / (np.linalg.norm(a-b) * np.linalg.norm(c-b))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

def calculate_abduction_angle(hip, knee, shoulder):
    hip2, knee2, shoulder2 = hip[:2], knee[:2], shoulder[:2]
    thigh = np.array(knee2) - np.array(hip2)
    vertical = np.array(shoulder2) - np.array(hip2)
    cosine = np.dot(thigh, vertical) / (np.linalg.norm(thigh) * np.linalg.norm(vertical))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

def calculate_foot_angle(ankle, foot_idx):
    vec = np.array(foot_idx[:2]) - np.array(ankle[:2])
    vertical = np.array([0, -1])
    cosine = np.dot(vec, vertical) / (np.linalg.norm(vec) * np.linalg.norm(vertical))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

def calculate_step_width(left_ankle, right_ankle):
    return abs(left_ankle[0] - right_ankle[0])

def estimate_height(frame):
    nose_y = frame[NOSE][1]
    foot_y = max(frame[LEFT_FOOT_INDEX][1], frame[RIGHT_FOOT_INDEX][1])
    return abs(nose_y - foot_y) if abs(nose_y - foot_y) > 0 else 1.0  # Избегаем деления на ноль

def calculate_velocity(prev_pos, curr_pos, frame_time=FRAME_TIME):
    if prev_pos is None:
        return 0.0
    return np.linalg.norm(np.array(curr_pos[:2]) - np.array(prev_pos[:2])) / frame_time

def analyze_gait(joint_data, total_frames, min_speed=MIN_SPEED_THRESHOLD, frame_time=FRAME_TIME):
    if not joint_data or len(joint_data) < MIN_FRAMES or (total_frames > 0 and len(joint_data) / total_frames < 0.6):
        return ('insufficient_data', 'Недостаточно кадров для анализа'), {'walking_frames': 0}

    walking_frames, prev_L, prev_R = [], None, None
    for frame in joint_data:
        L, R = frame[LEFT_ANKLE], frame[RIGHT_ANKLE]
        speed = (calculate_velocity(prev_L, L, frame_time) + calculate_velocity(prev_R, R, frame_time)) / 2
        if speed > min_speed:
            walking_frames.append(frame)
        prev_L, prev_R = L, R

    if len(walking_frames) < MIN_WALKING_FRAMES:
        return ('insufficient_data', 'Недостаточно кадров с движением'), {'walking_frames': len(walking_frames)}

    # Собираем метрики
    step_widths, left_abd, right_abd, left_foot, right_foot = [], [], [], [], []
    left_x, right_x, heights = [], [], []
    left_ankle_y, right_ankle_y = [], []  # Для расчёта симметрии траектории

    for f in walking_frames:
        height = estimate_height(f)
        step_widths.append(calculate_step_width(f[LEFT_ANKLE], f[RIGHT_ANKLE]) / height)
        left_abd.append(calculate_abduction_angle(f[LEFT_HIP], f[LEFT_KNEE], f[LEFT_SHOULDER]))
        right_abd.append(calculate_abduction_angle(f[RIGHT_HIP], f[RIGHT_KNEE], f[RIGHT_SHOULDER]))
        left_foot.append(calculate_foot_angle(f[LEFT_ANKLE], f[LEFT_FOOT_INDEX]))
        right_foot.append(calculate_foot_angle(f[RIGHT_ANKLE], f[RIGHT_FOOT_INDEX]))
        left_x.append(f[LEFT_KNEE][0])
        right_x.append(f[RIGHT_KNEE][0])
        left_ankle_y.append(f[LEFT_ANKLE][1])
        right_ankle_y.append(f[RIGHT_ANKLE][1])

    # Сглаживание данных для обнаружения пиков
    left_abd_smoothed = savgol_filter(left_abd, window_length=5, polyorder=2)
    right_abd_smoothed = savgol_filter(right_abd, window_length=5, polyorder=2)

    # Вычисляем агрегированные значения
    norm_sw = np.mean(step_widths)
    ab_sym = abs(np.median(left_abd) - np.median(right_abd)) / ((np.median(left_abd) + np.median(right_abd)) / 2)
    foot_sym = abs(np.median(left_foot) - np.median(right_foot)) / ((np.median(left_foot) + np.median(right_foot)) / 2)
    corr = np.corrcoef(left_x, right_x)[0, 1] if len(left_x) > 1 else 0
    abs_corr = abs(corr)

    peaks_L, _ = find_peaks(left_abd_smoothed, prominence=5)
    peaks_R, _ = find_peaks(right_abd_smoothed, prominence=5)
    times = np.diff(peaks_L) * frame_time if len(peaks_L) > 1 else []
    times = np.concatenate([times, np.diff(peaks_R) * frame_time]) if len(peaks_R) > 1 else times
    avg_time = np.mean(times) if len(times) > 0 else 0
    var_time = np.std(times) if len(times) > 0 else 0

    # Отклонения с корректировкой порогов
    devs = {}
    devs['step_width'] = max(0, 0.08 - norm_sw)/0.08 if norm_sw < 0.08 else max(0, norm_sw - 0.18)/0.18
    devs['abduction_symmetry'] = max(0, (ab_sym - 0.15)/0.15)
    devs['foot_symmetry'] = max(0, (foot_sym - 0.15)/0.15)
    devs['knee_symmetry'] = max(0, (1 - abs_corr) / 0.3)
    devs['rhythm'] = max(0, 0.4 - avg_time)/0.4 if avg_time < 0.4 else max(0, avg_time - 1.2)/1.2
    devs['rhythm_variability'] = max(0, var_time - 0.1)/0.1

    # Расчёт симметрии траектории движения лодыжек
    if len(left_ankle_y) > 1 and len(right_ankle_y) > 1:
        trajectory_correlation = np.corrcoef(left_ankle_y, right_ankle_y)[0, 1]
        left_std = np.std(left_ankle_y)
        right_std = np.std(right_ankle_y)
        amplitude_diff = abs(left_std - right_std) / max(left_std, right_std, 1e-5)
        asymmetry_deviation = 0
        if trajectory_correlation < 0.5:
            asymmetry_deviation += (0.5 - trajectory_correlation) / 0.5
        if amplitude_diff > 0.5:
            asymmetry_deviation += (amplitude_diff - 0.5) / 0.5
        asymmetry_deviation = min(asymmetry_deviation, 1.0)
    else:
        asymmetry_deviation = 0
    devs['asymmetry'] = asymmetry_deviation

    # Скорректированные веса
    total_dev = (devs['step_width']*0.1 + devs['abduction_symmetry']*0.1 +
                 devs['foot_symmetry']*0.1 + devs['knee_symmetry']*0.1 +
                 devs['rhythm']*0.15 + devs['rhythm_variability']*0.15)
    total_dev += asymmetry_deviation * 0.3  # Добавление метрики асимметрии

    # Подготовка словаря с результатами
    analysis = {
        'walking_frames': len(walking_frames),
        'avg_normalized_step_width': norm_sw,
        'avg_abduction_symmetry': ab_sym,
        'avg_foot_symmetry': foot_sym,
        'knee_correlation': corr,
        'average_step_time': avg_time,
        'step_time_variability': var_time,
        'total_deviation': total_dev,
        'deviations': devs
    }

    # Классификация с учётом асимметрии
    if asymmetry_deviation > 0.7:
        category = 'red'
        message = 'Обнаружена значительная асимметрия: Проверьте походку.'
    elif total_dev > 0.5:
        category = 'red'
        message = 'Обнаружены значительные отклонения: Проверьте асимметрию и ритм.'
    elif total_dev > 0.2:
        category = 'yellow'
        message = 'Обнаружены умеренные отклонения: Наблюдайте за параметрами походки.'
    else:
        category = 'green'
        message = 'Походка в пределах нормы.'

    return (category, message), analysis

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {
            'video_path': video_path,
            'gait_category': 'error',
            'gait_message': 'Не удалось открыть видео',
            'suitability_status': 'Непригодно: Не удалось открыть видеофайл',
            'total_frames': 0,
            'joint_data_frames': 0,
            'walking_frames': 0,
            'frame_proportion': 0.0,
            'avg_landmark_visibility': 0.0,
            'video_duration_seconds': 0.0,
            'warnings': ['Не удалось открыть видеофайл'],
            'minimum_requirements': MINIMUM_REQUIREMENTS,
            'avg_normalized_step_width': None,
            'avg_abduction_symmetry': None,
            'avg_foot_symmetry': None,
            'knee_correlation': None,
            'average_step_time': None,
            'step_time_variability': None,
            'total_deviation': None,
            'deviations': None
        }
    
    total_frames = 0
    joint_data = []
    visibilities = []
    warnings = []

    with mp.solutions.pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            total_frames += 1
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(image)
            if res.pose_landmarks:
                key_landmarks = [res.pose_landmarks.landmark[i] for i in [
                    NOSE, LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE,
                    LEFT_ANKLE, RIGHT_ANKLE, LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX,
                    LEFT_SHOULDER, RIGHT_SHOULDER
                ]]
                avg_visibility = np.mean([lm.visibility for lm in key_landmarks])
                visibilities.append(avg_visibility)
                if all(lm.visibility > MIN_VISIBILITY_THRESHOLD for lm in key_landmarks):
                    pts = [[lm.x, lm.y, lm.z] for lm in res.pose_landmarks.landmark]
                    joint_data.append(pts)
                mp.solutions.drawing_utils.draw_landmarks(frame, res.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
            cv2.imshow('Video', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
    cv2.destroyAllWindows()

    joint_data_frames = len(joint_data)
    frame_proportion = joint_data_frames / total_frames if total_frames > 0 else 0.0
    avg_landmark_visibility = np.mean(visibilities) if visibilities else 0.0
    video_duration = total_frames * FRAME_TIME

    # Проверка длительности видео
    if video_duration < MIN_DURATION_SECONDS:
        warnings.append(f"Длительность видео слишком короткая: {video_duration:.2f} секунд (< {MIN_DURATION_SECONDS} секунд)")
        return {
            'video_path': video_path,
            'gait_category': 'insufficient_data',
            'gait_message': 'Длительность видео слишком короткая для анализа',
            'suitability_status': f'Непригодно: Длительность видео < {MIN_DURATION_SECONDS} секунд',
            'total_frames': total_frames,
            'joint_data_frames': joint_data_frames,
            'walking_frames': 0,
            'frame_proportion': frame_proportion,
            'avg_landmark_visibility': avg_landmark_visibility,
            'video_duration_seconds': video_duration,
            'warnings': warnings,
            'minimum_requirements': MINIMUM_REQUIREMENTS,
            'avg_normalized_step_width': None,
            'avg_abduction_symmetry': None,
            'avg_foot_symmetry': None,
            'knee_correlation': None,
            'average_step_time': None,
            'step_time_variability': None,
            'total_deviation': None,
            'deviations': None
        }

    # Проверка видимости ключевых точек
    if avg_landmark_visibility < MIN_VISIBILITY_THRESHOLD:
        warnings.append(f"Низкая средняя видимость ключевых точек: {avg_landmark_visibility:.2f} (< {MIN_VISIBILITY_THRESHOLD})")

    if not joint_data:
        warnings.append("Ключевые точки не обнаружены ни в одном кадре")
        return {
            'video_path': video_path,
            'gait_category': 'error',
            'gait_message': 'Ключевые точки не обнаружены',
            'suitability_status': 'Непригодно: Ключевые точки не обнаружены',
            'total_frames': total_frames,
            'joint_data_frames': 0,
            'walking_frames': 0,
            'frame_proportion': 0.0,
            'avg_landmark_visibility': avg_landmark_visibility,
            'video_duration_seconds': video_duration,
            'warnings': warnings,
            'minimum_requirements': MINIMUM_REQUIREMENTS,
            'avg_normalized_step_width': None,
            'avg_abduction_symmetry': None,
            'avg_foot_symmetry': None,
            'knee_correlation': None,
            'average_step_time': None,
            'step_time_variability': None,
            'total_deviation': None,
            'deviations': None
        }

    gait_result, analysis = analyze_gait(joint_data, total_frames)
    walking_frames = analysis.get('walking_frames', 0)

    # Проверка количества кадров с движением
    if walking_frames < MIN_WALKING_FRAMES:
        warnings.append(f"Недостаточно кадров с движением: {walking_frames} (< {MIN_WALKING_FRAMES})")

    if gait_result[0] == 'insufficient_data':
        reason = gait_result[1]
        if joint_data_frames < MIN_FRAMES:
            suitability = f'Непригодно: Недостаточно кадров с данными суставов (< {MIN_FRAMES} кадров)'
        elif walking_frames < MIN_WALKING_FRAMES:
            suitability = f'Непригодно: Недостаточно кадров с движением (< {MIN_WALKING_FRAMES} кадров)'
        elif frame_proportion < 0.6:
            suitability = 'Непригодно: Низкая пропорция кадров (< 60% кадров с валидными ключевыми точками)'
        else:
            suitability = 'Непригодно: Неизвестная проблема'
        return {
            'video_path': video_path,
            'gait_category': 'insufficient_data',
            'gait_message': reason,
            'suitability_status': suitability,
            'total_frames': total_frames,
            'joint_data_frames': joint_data_frames,
            'walking_frames': walking_frames,
            'frame_proportion': frame_proportion,
            'avg_landmark_visibility': avg_landmark_visibility,
            'video_duration_seconds': video_duration,
            'warnings': warnings,
            'minimum_requirements': MINIMUM_REQUIREMENTS,
            'avg_normalized_step_width': None,
            'avg_abduction_symmetry': None,
            'avg_foot_symmetry': None,
            'knee_correlation': None,
            'average_step_time': None,
            'step_time_variability': None,
            'total_deviation': None,
            'deviations': None
        }

    # Объединяем результаты
    results = {
        'video_path': video_path,
        'gait_category': gait_result[0],
        'gait_message': gait_result[1],
        'suitability_status': 'Пригодно',
        'total_frames': total_frames,
        'joint_data_frames': joint_data_frames,
        'walking_frames': walking_frames,
        'frame_proportion': frame_proportion,
        'avg_landmark_visibility': avg_landmark_visibility,
        'video_duration_seconds': video_duration,
        'warnings': warnings,
        'minimum_requirements': MINIMUM_REQUIREMENTS,
        'avg_normalized_step_width': analysis['avg_normalized_step_width'],
        'avg_abduction_symmetry': analysis['avg_abduction_symmetry'],
        'avg_foot_symmetry': analysis['avg_foot_symmetry'],
        'knee_correlation': analysis['knee_correlation'],
        'average_step_time': analysis['average_step_time'],
        'step_time_variability': analysis['step_time_variability'],
        'total_deviation': analysis['total_deviation'],
        'deviations': analysis['deviations']
    }
    return results