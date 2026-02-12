# Внешние зависимости
from PIL import Image
from pdf2image import convert_from_bytes
import easyocr
import torch
import numpy as np
import cv2
# Внутренние модули
from app.config import get_config


config = get_config()


class RecognizedOCR:
    def __init__(self, y_tolerance: int):
        self.y_tolerance = y_tolerance
        self.reader = None
        self.init_gpu()

    def init_gpu(self):
        """Инициализация EasyOCR с GPU"""
        try:
            use_gpu = torch.cuda.is_available()

            # Инициализация EasyOCR для русского языка с оптимизацией для GPU
            self.reader = easyocr.Reader(
                ['ru', 'en'],  # русский и английский языки
                gpu=use_gpu,
                download_enabled=True,
                model_storage_directory=None,
                user_network_directory=None
            )

            config.logger.info(f"EasyOCR инициализирован, GPU: {use_gpu}")

            if use_gpu:
                gpu_name = torch.cuda.get_device_name(0)
                config.logger.info(f"Используется GPU: {gpu_name}")
                # Оптимизация для CUDA
                torch.backends.cudnn.benchmark = True
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

        except Exception as e:
            config.logger.error(f"Ошибка инициализации EasyOCR: {e}")

    def extract_text_from_pdf_bytes(self, pdf_bytes: bytes):
        if self.reader is None:
            config.logger.error("EasyOCR не инициализирован")
            return None

        images = convert_from_bytes(
            pdf_bytes,
            dpi=250,  # Снизил DPI для скорости, качество остается хорошим
            fmt="JPEG",
            thread_count=4,  # Увеличил количество потоков
            use_pdftocairo=True,  # Более быстрый рендерер
            strict=False
        )

        all_text = []
        for page_num, image in enumerate(images):
            processed_image = self._fast_optimize_image(image)

            img_np = np.array(processed_image)

            result = self._ocr_worker(img_np)
            if result:  # Проверяем, что результат не None
                text = self._reconstruct_text(result)
                all_text.append(text)

        return "\n".join(all_text)

    @staticmethod
    def _fast_optimize_image(image: Image.Image) -> Image.Image:
        """Быстрая оптимизация изображения для GPU"""
        try:
            # Быстрая конвертация в RGB
            if image.mode != 'RGB':
                image = image.convert('RGB')

            original_width, original_height = image.size

            # Быстрое увеличение разрешения только если действительно нужно
            if max(original_width, original_height) < 1600:  # Снизил порог
                scale_factor = min(2000 / max(original_width, original_height), 2.0)
                new_width = int(original_width * scale_factor)
                new_height = int(original_height * scale_factor)
                image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

            # Быстрая обработка через OpenCV
            img_np = np.array(image)

            # Быстрое улучшение контраста
            img_contrast = cv2.convertScaleAbs(img_np, alpha=1.2, beta=0)

            # Быстрое шумоподавление
            img_denoised = cv2.medianBlur(img_contrast, 1)  # Уменьшил ядро

            return Image.fromarray(img_denoised)

        except Exception as e:
            config.logger.error(f"Ошибка оптимизации изображения: {e}")
            return image

    def _ocr_worker(self, img_np):
        try:
            result = self.reader.readtext(
                img_np,
                batch_size=16,  # Сколько частиц изображения обрабатывать за один раз
                paragraph=False,  # Группировать слова в абзацы автоматически
                detail=1,
                # Возвращать полную информацию (координаты + уверенность) detail=0 - только текст (быстрее)
                contrast_ths=0.3,  # Порог контраста для обнаружения текста
                adjust_contrast=0.5,  # Насколько усиливать контраст изображения 0.5 - среднее усиление
                width_ths=0.7,  # Максимальная ширина для объединения слов в строку
                decoder="greedy",
                # Алгоритм преобразования нейросетевых данных в текст: greedy: Быстрый, но менее точный; beamsearch: Медленнее, но точнее
                # beamWidth=4, # Сколько вариантов текста рассматривать (только для beamsearch) При greedy: Игнорируется
                min_size=10,  # Минимальный размер текста для распознавания (в пикселях)
                text_threshold=0.6,  # Минимальная уверенность что это текст
                link_threshold=0.6,  # Уверенность для соединения символов в слова
                mag_ratio=1.0,  # Без увеличения
                slope_ths=0.1,  # Допустимый наклон текста (в радианах) 0.1 - небольшой наклон разрешен
                ycenter_ths=0.5,  # Допуск по вертикали для объединения в строки
                height_ths=0.5,  # Допуск по высоте текста для объединения
                add_margin=0.02  # Добавлять поля вокруг текста (2% от размера)
            )

            return result

        except Exception as e:
            config.logger.error(f"Ошибка в ocr_worker: {e}")

    def _reconstruct_text(self, result) -> str:
        """
        Основной метод для восстановления текста из координат слов
        """
        if not result:
            return ""

        # Группируем слова в строки
        lines = self._group_into_lines(result)
        reconstructed_lines = (
                    ' '.join(word['text'] for word in sorted(line, key=lambda w: w['left']))
                    for line in lines
                )

        return '\n'.join(reconstructed_lines)

    def _group_into_lines(self, results):
        """Группирует слова в строки на основе Y-координат"""
        if not results:
            return []

        word_data = []

        for result in results:
            if len(result) >= 2:
                bbox, text = result[0], result[1]

                # Получаем координаты bounding box
                points = np.array(bbox)

                left = points[0][0]
                top = points[0][1]
                right = points[2][0]
                bottom = points[2][1]

                word_data.append({
                    "text": str(text).strip(),
                    "left": left,
                    "right": right,
                    "top": top,
                    "bottom": bottom,
                    "avg_y": (top + bottom) / 2
                })

        sorted_words = sorted(word_data, key=lambda w: w["avg_y"])
        lines = []
        current_line = [sorted_words[0]]
        current_y = sorted_words[0]["avg_y"]

        for word in sorted_words[1:]:
            # Если слово находится достаточно близко по Y, добавляем в текущую строку
            if abs(word["avg_y"] - current_y) <= self.y_tolerance:
                current_line.append(word)
            else:
                # Начинаем новую строку
                lines.append(current_line)
                current_line = [word]
                current_y = word["avg_y"]

        if current_line:
            lines.append(current_line)

        return lines
