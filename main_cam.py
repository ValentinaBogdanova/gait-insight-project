# THIS IS THE MAIN FILE FOR THE GAIT CHECKER PROGRAM FOR REAL-TIME GAIT ANALYSIS


# THIS IS THE MAIN FILE FOR THE GAIT CHECKER PROGRAM FOR REAL-TIME GAIT ANALYSIS
import cv2
import json
from datetime import datetime
import os
import time
import ctypes
from camera_handler import initialize_camera, detect_joints
from data_recorder import record_data
from gait_analyzer import analyze_gait
from report_generator import generate_report

# Функция для активации окна на Windows
def activate_window(window_name):
    hwnd = ctypes.windll.user32.FindWindowW(None, window_name)
    if hwnd:
        ctypes.windll.user32.SetForegroundWindow(hwnd)
        ctypes.windll.user32.BringWindowToTop(hwnd)
        print(f"✅ Window '{window_name}' activated.")
    else:
        print(f"⚠️ Could not find window '{window_name}'.")

def get_user_choice(prompt, cap):
    """
    Ждёт нажатия 'n' или 'e' в окне OpenCV и возвращает соответствующий символ.
    Отображает кадры с камеры во время ожидания.
    """
    print(prompt)
    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to read frame from camera.")
            break
        cv2.imshow('Camera', frame)
        key = cv2.waitKey(50) & 0xFF
        if key == ord('n'):
            return 'n'
        elif key == ord('e'):
            return 'e'
        # Проверка, активно ли окно
        try:
            if cv2.getWindowProperty('Camera', cv2.WND_PROP_VISIBLE) < 1:
                print("❌ Camera window closed. Exiting.")
                return 'e'
        except cv2.error:
            print("❌ Camera window error. Exiting.")
            return 'e'

def main():
    # Основной цикл программы
    while True:
        cap = initialize_camera()
        if detect_joints(cap):
            print("✅ Joints detected. Click on the camera window and press 's' to start gait recording (or press 'q' to exit).")
            activate_window('Camera')  # Активируем окно камеры
            start_time = time.time()
            timeout = 30  # Секунды для автоматического выхода
            frame_count = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️ Failed to read frame from camera.")
                    break
                frame_count += 1
                cv2.imshow('Camera', frame)
                # Увеличенная задержка для надежной обработки ввода
                key = cv2.waitKey(50) & 0xFF
                if key == ord('s'):
                    print("✅ 's' pressed. Starting recording.")
                    break
                if key == ord('q'):
                    print("❌ 'q' pressed. Exiting.")
                    cap.release()
                    cv2.destroyAllWindows()
                    return
                if key != 0xFF:  # Отладка: выводим код любой нажатой клавиши
                    print(f"ℹ️ Key pressed: {key}")
                elapsed_time = time.time() - start_time
                if elapsed_time > timeout:
                    print("❌ No input received for 30 seconds. Exiting.")
                    cap.release()
                    cv2.destroyAllWindows()
                    return
                # Отладка производительности
                if frame_count % 100 == 0:
                    print(f"Processed {frame_count} frames, elapsed time: {elapsed_time:.2f} seconds.")
                # Проверка, активно ли окно
                try:
                    if cv2.getWindowProperty('Camera', cv2.WND_PROP_VISIBLE) < 1:
                        print("❌ Camera window closed. Exiting.")
                        cap.release()
                        cv2.destroyAllWindows()
                        return
                except cv2.error:
                    print("❌ Camera window error. Exiting.")
                    cap.release()
                    cv2.destroyAllWindows()
                    return
            joint_data = record_data(cap)
            if joint_data:
                # Формирование имени файла на основе временной метки
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                
                # Папки для сохранения
                coordinates_dir = r"C:\Users\Acer\Desktop\Internship\gait_checker\json_coordinates"
                results_dir = r"C:\Users\Acer\Desktop\Internship\gait_checker\web_cam_results"
                
                # Создание папок, если они не существуют
                for directory in [coordinates_dir, results_dir]:
                    if not os.path.exists(directory):
                        os.makedirs(directory)
                
                # Сохранение координат только в json_coordinates
                coordinates_filename = os.path.join(coordinates_dir, f"gait_coordinates_{timestamp}.json")
                with open(coordinates_filename, 'w') as f:
                    json.dump(joint_data, f)
                
                # Анализ походки
                total_frames = len(joint_data)
                gait_result, analysis = analyze_gait(joint_data, total_frames)
                
                # Подготовка результатов для отчета и сохранения
                results = {
                    'total_frames': total_frames,
                    'joint_data_frames': len(joint_data),
                    'walking_frames': analysis.get('walking_frames', 0),
                    'frame_proportion': analysis.get('walking_frames', 0) / total_frames if total_frames > 0 else 0,
                    'avg_landmark_visibility': 0.5,  # Заглушка, можно рассчитать при необходимости
                    'video_duration_seconds': total_frames * (1/30),
                    'suitability_status': 'Suitable' if gait_result[0] != 'insufficient_data' else 'Unsuitable',
                    'gait_category': gait_result[0],
                    'gait_message': gait_result[1],
                    'avg_normalized_step_width': analysis.get('avg_normalized_step_width'),
                    'avg_abduction_symmetry': analysis.get('avg_abduction_symmetry'),
                    'avg_foot_symmetry': analysis.get('avg_foot_symmetry'),
                    'knee_correlation': analysis.get('knee_correlation'),
                    'average_step_time': analysis.get('average_step_time'),
                    'step_time_variability': analysis.get('step_time_variability'),
                    'total_deviation': analysis.get('total_deviation'),
                    'deviations': analysis.get('deviations'),
                    'coordinates_file': coordinates_filename,  # Путь к файлу координат для связи
                    'minimum_requirements': '≥ 90 valid frames with joint data and motion, ratio ≥ 0.6, visibility > 0.4, duration ≥ 3.0 sec'
                }
                
                # Сохранение результатов анализа в web_cam_results
                results_filename = os.path.join(results_dir, f"gait_results_{timestamp}.json")
                with open(results_filename, 'w') as f:
                    json.dump(results, f)
                
                # Вывод информации о сохранении
                print(f"📁 Coordinates saved to {coordinates_filename}")
                print(f"📁 Analysis results saved to {results_filename}")
                
                # Генерация отчета
                generate_report(results)
                
                # Выбор пользователя через окно камеры
                choice = get_user_choice("Press 'n' in the camera window to retry with a new recording or 'e' to exit.", cap)
                if choice.lower() == 'e':
                    break
            else:
                # Выбор пользователя через окно камеры
                choice = get_user_choice("Press 'n' in the camera window to retry or 'e' to exit.", cap)
                if choice.lower() == 'e':
                    break
        else:
            # Выбор пользователя через окно камеры
            choice = get_user_choice("Press 'n' in the camera window to retry or 'e' to exit.", cap)
            if choice.lower() == 'e':
                break
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()