import cv2
import mediapipe as mp
import pandas as pd
import sys
import argparse
import os
from gait_analysis import process_video

# Список папок с видео для пакетного анализа
video_dirs = [
    'C:/Users/Acer/Desktop/Internship/gait_checker/video_samples/video_office',
    'C:/Users/Acer/Desktop/Internship/gait_checker/video_samples/video_friends',
    'C:/Users/Acer/Desktop/Internship/gait_checker/video_samples/video_me',
    'C:/Users/Acer/Desktop/Internship/gait_checker/video_samples/video_students',
    'C:/Users/Acer/Desktop/Internship/gait_checker/video_samples/video_ania_vania',
]

def print_gait_analysis(results):
    """
    Выводит результаты анализа походки и параметры видео в консоль в читаемом формате.
    
    :param results: Словарь с результатами анализа походки, параметрами видео и предупреждениями.
    """
    print("=== Параметры видео ===")
    print(f"Общее количество кадров: {results['total_frames']}")
    print(f"Кадры с данными суставов: {results['joint_data_frames']}")
    print(f"Кадры с движением: {results['walking_frames']}")
    print(f"Пропорция кадров: {results['frame_proportion']:.2f}")
    print(f"Средняя видимость ключевых точек: {results['avg_landmark_visibility']:.2f}")
    print(f"Длительность видео: {results['video_duration_seconds']:.2f} секунд")
    print(f"Статус пригодности: {results['suitability_status']}")
    print("Минимальные требования:")
    print(f"  {results['minimum_requirements']}")
    
    # Вывод предупреждений, если они есть
    if results.get('warnings'):
        print("\n=== Предупреждения ===")
        for warning in results['warnings']:
            print(f"- {warning}")

    print("\n=== Анализ походки ===")
    if results['gait_category'] in ['error', 'insufficient_data']:
        print(results['gait_message'])
    else:
        devs = results['deviations']
        print("1. Ширина шага:")
        print(f"   - Норма: 0.08–0.18")
        print(f"   - Значение: {results['avg_normalized_step_width']:.2f}")
        print(f"   - Отклонение: {devs['step_width']:.2f}")
        print("2. Симметрия угла отведения бедра:")
        print(f"   - Норма: <0.15")
        print(f"   - Значение: {results['avg_abduction_symmetry']:.2f}")
        print(f"   - Отклонение: {devs['abduction_symmetry']:.2f}")
        print("3. Симметрия угла стопы:")
        print(f"   - Норма: <0.15")
        print(f"   - Значение: {results['avg_foot_symmetry']:.2f}")
        print(f"   - Отклонение: {devs['foot_symmetry']:.2f}")
        print("4. Симметрия движения коленей:")
        print(f"   - Норма: >0.7")
        print(f"   - Значение: {results['knee_correlation']:.2f}")
        print(f"   - Отклонение: {devs['knee_symmetry']:.2f}")
        print("5. Среднее время шага:")
        print(f"   - Норма: 0.4–1.2 с")
        print(f"   - Значение: {results['average_step_time']:.2f} с")
        print(f"   - Отклонение: {devs['rhythm']:.2f}")
        print("6. Вариабельность времени шага:")
        print(f"   - Норма: <0.1 с")
        print(f"   - Значение: {results['step_time_variability']:.2f} с")
        print(f"   - Отклонение: {devs['rhythm_variability']:.2f}")
        print("7. Асимметрия:")
        print(f"   - Норма: <0.7")
        print(f"   - Значение: {devs['asymmetry']:.2f}")
        print(f"Общее отклонение: {results['total_deviation']:.2f}")
        print(f"Категория походки: ({results['gait_category']}, '{results['gait_message']}')")

def process_videos_in_dir(directory):
    """
    Обрабатывает все видео в указанной папке и возвращает список результатов анализа.
    
    :param directory: Путь к папке, содержащей видеофайлы для обработки.
    :return: Список словарей, каждый из которых содержит результаты анализа одного видео.
    """
    all_results = []
    if not os.path.exists(directory):
        print(f"Папка {directory} не существует.")
        return all_results
    for video_file in os.listdir(directory):
        if video_file.endswith(('.mp4', '.avi', '.mov')):
            video_path = os.path.join(directory, video_file)
            print(f"Обработка {video_path}...")
            results = process_video(video_path)
            # Проверяем, содержит ли результат все необходимые ключи
            required_keys = [
                'avg_normalized_step_width', 'avg_abduction_symmetry', 'avg_foot_symmetry',
                'knee_correlation', 'average_step_time', 'step_time_variability',
                'total_deviation', 'deviations', 'video_path', 'gait_category', 'gait_message',
                'suitability_status', 'total_frames', 'joint_data_frames', 'walking_frames',
                'frame_proportion', 'avg_landmark_visibility', 'video_duration_seconds',
                'warnings', 'minimum_requirements'
            ]
            for key in required_keys:
                if key not in results:
                    results[key] = None
            all_results.append(results)
    return all_results

def process_all_videos(dirs=None, output_csv=None):
    """
    Обрабатывает все видео в указанных или предопределенных папках и сохраняет результаты в CSV-файл.
    
    :param dirs: Список путей к папкам с видео (если None, используются пути из video_dirs).
    :param output_csv: Путь к выходному CSV-файлу (если None, имя файла генерируется автоматически).
    """
    all_results = []
    directories = dirs if dirs else video_dirs

    for video_dir in directories:
        all_results.extend(process_videos_in_dir(video_dir))

    if all_results:
        df = pd.DataFrame(all_results)
        # Выбираем имя выходного файла
        if output_csv:
            out_fname = output_csv
        elif dirs and len(dirs) == 1:
            base = os.path.basename(dirs[0].rstrip('/\\'))
            suffix = base[len('video_'):] if base.startswith('video_') else base
            out_fname = f'gait_analysis_results_{suffix}.csv'
        else:
            out_fname = 'gait_analysis_results.csv'

        try:
            df.to_csv(out_fname, index=False)
            print(f"Результаты сохранены в {out_fname}")
        except Exception as e:
            print(f"Ошибка при сохранении результатов: {e}")
    else:
        print("Нет валидных результатов для сохранения.")

def main():
    """
    Основная функция программы, обрабатывает аргументы командной строки и запускает анализ походки.
    Поддерживает анализ одного видео, всех видео в одной папке или всех видео в предопределенных папках.
    """
    parser = argparse.ArgumentParser(description="Скрипт анализа походки")
    parser.add_argument('video_path', nargs='?', help="Путь к видеофайлу для анализа")
    parser.add_argument('--all', action='store_true', help="Анализировать все видео в предопределенных папках")
    parser.add_argument('--dir', help="Анализировать все видео в указанной папке")
    parser.add_argument('-o', '--output', help="Имя выходного CSV-файла (опционально)", default=None)
    
    args = parser.parse_args()

    if args.all:
        process_all_videos(output_csv=args.output)
    elif args.dir:
        process_all_videos([args.dir], output_csv=args.output)
    elif args.video_path:
        results = process_video(args.video_path)
        print_gait_analysis(results)
    else:
        print("Использование: python main.py <path_to_video> [--all | --dir <directory>]")
        sys.exit(1)

if __name__ == '__main__':
    main()