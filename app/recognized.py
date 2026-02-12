# Внешние зависимости
from typing import Optional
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
                ["ru", "en"],  # русский и английский языки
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

    def extract_text_from_pdf_bytes(self, pdf_bytes: bytes) -> Optional[str]:
        """Основной метод извлечения текста из PDF"""
        try:
            if self.reader is None:
                config.logger.error("EasyOCR не инициализирован")
                return None

            return self._extract_text_with_ocr_from_bytes(pdf_bytes)

        except Exception as e:
            config.logger.error(f"Ошибка при извлечении текста: {e}")
            return None

    def _extract_text_with_ocr_from_bytes(self, pdf_bytes: bytes) -> str:
        """Конвертация PDF и обработка каждой страницы с оптимизацией для GPU"""
        try:
            config.logger.info("Конвертация PDF в изображения...")

            # Конвертация PDF в изображения с оптимизированными параметрами
            images = convert_from_bytes(
                pdf_bytes,
                dpi=250,  # Снизил DPI для скорости, качество остается хорошим
                fmt="JPEG",
                thread_count=4,  # Увеличил количество потоков
                use_pdftocairo=True,  # Более быстрый рендерер
                strict=False
            )

            all_text = []

            # Обрабатываем все изображения последовательно для максимальной скорости GPU
            for i, image in enumerate(images):
                config.logger.info(f"Обработка страницы {i + 1}/{len(images)}...")

                # Быстрая оптимизация изображения
                processed_image = self._fast_optimize_image(image)

                # Распознавание текста с увеличенным batch_size
                page_text = self._perform_ocr_easy_fast(processed_image, i)
                if page_text.strip():
                    all_text.append(f"--- Страница {i + 1} ---\n{page_text}")

            return "\n\n".join(all_text)

        except Exception as e:
            config.logger.error(f"Ошибка OCR: {e}")
            return ""

    @staticmethod
    def _fast_optimize_image(image: Image.Image) -> Image.Image:
        """Быстрая оптимизация изображения для GPU"""
        try:
            # Быстрая конвертация в grayscale
            if image.mode != 'L':
                image = image.convert('L')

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

    def _perform_ocr_easy_fast(self, image: Image.Image, page_num: int) -> str:
        """Быстрое распознавание текста с оптимизацией для GPU"""
        try:
            # Быстрая конвертация в RGB
            if image.mode != "RGB":
                image = image.convert("RGB")

            image_np = np.array(image)

            # Оптимизированные параметры для мощной видеокарты
            results = self.reader.readtext(
                image_np,
                batch_size=16,  # Увеличил для заполнения GPU
                paragraph=False,  # Отключил для скорости, обработаем сами
                detail=1,
                contrast_ths=0.1,  # Снизил пороги для большей чувствительности
                adjust_contrast=0.5,
                width_ths=0.7,
                decoder="greedy",  # Более быстрый декодер
                beamWidth=1,  # Минимальное значение для скорости
                min_size=2,  # Минимальный размер текста
                text_threshold=0.4,  # Более низкий порог
                link_threshold=0.4,
                mag_ratio=1.0  # Без увеличения
            )

            return self._reconstruct_text(results)

        except Exception as e:
            config.logger.error(f"EasyOCR ошибка на странице {page_num + 1}: {e}")
            return ""

    def _reconstruct_text(self, result) -> str:
        """
        Основной метод для восстановления текста из координат слов
        """
        # Группируем слова в строки
        lines = self._group_into_lines(result)

        reconstructed_lines = (
            ' '.join(word['text'] for word in sorted(line, key=lambda w: w['left']))
            for line in lines
        )

        return '\n'.join(reconstructed_lines)

    def _group_into_lines(self, results):
        """Группирует слова в строки на основе Y-координат"""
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
                    "text": text.strip(),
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