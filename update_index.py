#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ЗАДАНИЕ 6: АВТОМАТИЧЕСКОЕ ОБНОВЛЕНИЕ БАЗЫ ЗНАНИЙ
==================================================
- Мониторинг локальной папки incoming/
- Инкрементальное обновление индекса
- Детальное логирование
"""

import os
import json
import hashlib
import time
import shutil
import logging
import argparse
import chardet
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# ==================== ИМПОРТЫ ====================
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

# ==================== НАСТРОЙКА ЛОГИРОВАНИЯ ====================

def setup_logging():
    """Настройка логирования в файл и консоль"""

    log_dir = Path(".\\logs")
    log_dir.mkdir(exist_ok=True)

    log_file = log_dir / f"update_{datetime.now().strftime('%Y%m%d')}.log"

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

logger = setup_logging()

# ==================== КОНФИГУРАЦИЯ ====================

@dataclass
class UpdateConfig:
    """Конфигурация обновления индекса"""

    # Источник данных - только локальная папка incoming
    SOURCE_DIR: str = ".\\knowledge_base\\incoming"
    PROCESSED_DIR: str = ".\\knowledge_base\\processed"
    ERROR_DIR: str = ".\\knowledge_base\\errors"

    # Директория индекса
    INDEX_DIR: str = ".\\vector_index_faiss"
    CACHE_DIR: str = ".\\huggingface_cache"

    # Модель эмбеддингов
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384

    # Параметры чанков
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    MIN_CHUNK_SIZE: int = 100

    # Поддерживаемые расширения
    SUPPORTED_EXTENSIONS: List[str] = None

    def __post_init__(self):
        if self.SUPPORTED_EXTENSIONS is None:
            self.SUPPORTED_EXTENSIONS = ['.txt', '.md', '.rst']

        # Создаем все необходимые директории
        for dir_path in [self.SOURCE_DIR, self.PROCESSED_DIR, self.ERROR_DIR,
                         self.INDEX_DIR, self.CACHE_DIR]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)

config = UpdateConfig()

# ==================== КЛАССЫ ДЛЯ ОБНОВЛЕНИЯ ====================

class DocumentSource:
    """Мониторинг локальной папки incoming"""

    def __init__(self, config: UpdateConfig):
        self.config = config
        self.processed_files = self._load_processed_files()

    def _load_processed_files(self) -> Dict[str, str]:
        """Загрузка информации об обработанных файлах"""
        processed_file = Path(config.PROCESSED_DIR) / "processed.json"
        if processed_file.exists():
            with open(processed_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    def _save_processed_files(self):
        """Сохранение информации об обработанных файлах"""
        processed_file = Path(config.PROCESSED_DIR) / "processed.json"
        with open(processed_file, 'w', encoding='utf-8') as f:
            json.dump(self.processed_files, f, indent=2)

    def _detect_encoding(self, file_path: Path) -> str:
        """Определение кодировки файла"""
        with open(file_path, 'rb') as f:
            raw_data = f.read(10000)
            result = chardet.detect(raw_data)
            return result['encoding'] or 'utf-8'

    def _read_file_safe(self, file_path: Path) -> Optional[str]:
        """Безопасное чтение файла с автоматическим определением кодировки"""
        try:
            # Сначала пробуем utf-8
            return file_path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            try:
                # Пробуем windows-1251
                return file_path.read_text(encoding='windows-1251')
            except UnicodeDecodeError:
                try:
                    # Пробуем cp866
                    return file_path.read_text(encoding='cp866')
                except UnicodeDecodeError:
                    try:
                        # Автоопределение кодировки
                        encoding = self._detect_encoding(file_path)
                        return file_path.read_text(encoding=encoding)
                    except Exception as e:
                        logger.error(f"   ❌ Не удалось определить кодировку: {e}")
                        return None

    def scan_incoming_folder(self) -> List[Path]:
        """Сканирование папки incoming на новые файлы"""
        source_dir = Path(self.config.SOURCE_DIR)
        new_files = []

        for ext in self.config.SUPPORTED_EXTENSIONS:
            for file_path in source_dir.glob(f"*{ext}"):
                # Проверяем размер файла
                if file_path.stat().st_size == 0:
                    logger.warning(f"⚠️ Пустой файл: {file_path.name}")
                    continue

                # Проверяем, не обработан ли файл
                file_hash = self._get_file_hash(file_path)

                if file_path.name not in self.processed_files:
                    new_files.append(file_path)
                    logger.info(f"📄 Найден новый файл: {file_path.name}")
                elif self.processed_files[file_path.name] != file_hash:
                    logger.info(f"📄 Файл изменен: {file_path.name}")
                    new_files.append(file_path)

        return new_files

    def _get_file_hash(self, file_path: Path) -> str:
        """Вычисление хеша файла"""
        hasher = hashlib.md5()
        with open(file_path, 'rb') as f:
            buf = f.read(65536)
            while len(buf) > 0:
                hasher.update(buf)
                buf = f.read(65536)
        return hasher.hexdigest()

    def mark_processed(self, file_path: Path, success: bool = True):
        """Пометить файл как обработанный"""
        if success:
            target_dir = Path(self.config.PROCESSED_DIR)
            logger.info(f"✅ Файл обработан: {file_path.name}")
        else:
            target_dir = Path(self.config.ERROR_DIR)
            logger.error(f"❌ Ошибка обработки: {file_path.name}")

        # Копируем файл
        target_path = target_dir / file_path.name
        shutil.copy2(file_path, target_path)

        # Обновляем запись
        self.processed_files[file_path.name] = self._get_file_hash(file_path)

        # Удаляем исходный файл
        file_path.unlink()

        # Сохраняем состояние
        self._save_processed_files()

class TextChunker:
    """Разбиение текста на чанки"""

    def __init__(self, config: UpdateConfig):
        self.config = config

    def split_text(self, text: str, source: str) -> List[Dict]:
        """Разбиение текста на чанки"""
        chunks = []

        # Простая очистка
        text = self._clean_text(text)
        if not text:
            return []

        # Разбиваем на абзацы
        paragraphs = text.split('\n\n')
        current_chunk = ""
        char_position = 0

        for para_idx, para in enumerate(paragraphs):
            para = para.strip()
            if not para:
                continue

            if len(current_chunk) + len(para) + 2 <= self.config.CHUNK_SIZE:
                current_chunk += para + "\n\n"
            else:
                if current_chunk:
                    chunks.append(self._create_chunk(
                        current_chunk.strip(), source, len(chunks), char_position
                    ))
                    char_position += len(current_chunk) + 1
                    current_chunk = para + "\n\n"
                else:
                    current_chunk = para + "\n\n"

        if current_chunk:
            chunks.append(self._create_chunk(
                current_chunk.strip(), source, len(chunks), char_position
            ))

        return [c for c in chunks if len(c["content"]) >= self.config.MIN_CHUNK_SIZE]

    def _clean_text(self, text: str) -> str:
        """Очистка текста"""
        import re
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def _create_chunk(self, content: str, source: str, idx: int, pos: int) -> Dict:
        """Создание чанка с метаданными"""
        return {
            "id": f"{source}_chunk_{idx}_{datetime.now().strftime('%Y%m%d')}",
            "source": source,
            "content": content,
            "content_preview": content[:200] + "..." if len(content) > 200 else content,
            "chunk_index": idx,
            "char_start": pos,
            "char_end": pos + len(content),
            "char_count": len(content),
            "word_count": len(content.split()),
            "created_at": datetime.now().isoformat()
        }

class VectorIndex:
    """Управление векторным индексом"""

    def __init__(self, config: UpdateConfig):
        self.config = config
        self.model = None
        self.index = None
        self.chunks = []
        self.id_to_idx = {}
        self.idx_to_id = {}
        self._load_model()
        self._load_index()

    def _load_model(self):
        """Загрузка модели эмбеддингов"""
        logger.info("📦 Загрузка модели эмбеддингов...")
        cache_folder = Path(self.config.CACHE_DIR) / "sentence_transformers"
        cache_folder.mkdir(parents=True, exist_ok=True)

        self.model = SentenceTransformer(
            self.config.EMBEDDING_MODEL,
            cache_folder=str(cache_folder)
        )
        logger.info("   ✅ Модель загружена")

    def _load_index(self):
        """Загрузка существующего индекса"""
        index_file = Path(self.config.INDEX_DIR) / "faiss.index"
        chunks_file = Path(self.config.INDEX_DIR) / "chunks.json"
        mapping_file = Path(self.config.INDEX_DIR) / "mapping.json"

        if index_file.exists():
            self.index = faiss.read_index(str(index_file))
            logger.info(f"📚 Загружен индекс: {self.index.ntotal} векторов")
        else:
            self.index = faiss.IndexFlatL2(self.config.EMBEDDING_DIM)
            logger.info("🆕 Создан новый индекс")

        if chunks_file.exists():
            with open(chunks_file, 'r', encoding='utf-8') as f:
                self.chunks = json.load(f)

        if mapping_file.exists():
            with open(mapping_file, 'r', encoding='utf-8') as f:
                mapping = json.load(f)
                self.id_to_idx = mapping["id_to_idx"]
                self.idx_to_id = {int(k): v for k, v in mapping["idx_to_id"].items()}

    def add_chunks(self, new_chunks: List[Dict]) -> Tuple[int, int]:
        """
        Добавление новых чанков в индекс

        Returns:
            (количество добавленных, количество дубликатов)
        """
        if not new_chunks:
            return 0, 0

        # Извлекаем текст и генерируем эмбеддинги
        texts = [c["content"] for c in new_chunks]
        logger.info(f"🧠 Генерация эмбеддингов для {len(texts)} чанков...")

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        # Проверка на дубликаты
        existing_ids = {c["id"] for c in self.chunks}
        duplicates = 0
        chunks_to_add = []
        embeddings_to_add = []

        for chunk, emb in zip(new_chunks, embeddings):
            if chunk["id"] in existing_ids:
                duplicates += 1
                continue
            chunks_to_add.append(chunk)
            embeddings_to_add.append(emb)

        if not chunks_to_add:
            return 0, duplicates

        # Добавляем в индекс
        start_idx = self.index.ntotal
        self.index.add(np.array(embeddings_to_add))

        # Обновляем маппинг
        for i, chunk in enumerate(chunks_to_add):
            idx = start_idx + i
            self.id_to_idx[chunk["id"]] = idx
            self.idx_to_id[idx] = chunk["id"]
            self.chunks.append(chunk)

        logger.info(f"   ✅ Добавлено {len(chunks_to_add)} чанков")

        return len(chunks_to_add), duplicates

    def save(self):
        """Сохранение индекса"""
        # Сохраняем FAISS индекс
        faiss.write_index(self.index, str(Path(self.config.INDEX_DIR) / "faiss.index"))

        # Сохраняем чанки
        with open(Path(self.config.INDEX_DIR) / "chunks.json", 'w', encoding='utf-8') as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

        # Сохраняем маппинг
        with open(Path(self.config.INDEX_DIR) / "mapping.json", 'w', encoding='utf-8') as f:
            json.dump({
                "id_to_idx": self.id_to_idx,
                "idx_to_id": self.idx_to_id
            }, f, indent=2)

        logger.info(f"💾 Индекс сохранен в {self.config.INDEX_DIR}")

    def get_stats(self) -> Dict:
        """Получение статистики индекса"""
        return {
            "total_chunks": len(self.chunks),
            "total_vectors": self.index.ntotal,
            "embedding_dim": self.config.EMBEDDING_DIM,
            "last_updated": datetime.now().isoformat()
        }

class IndexUpdater:
    """Автоматическое обновление индекса"""

    def __init__(self, config: UpdateConfig):
        self.config = config
        self.source = DocumentSource(config)
        self.chunker = TextChunker(config)
        self.index = VectorIndex(config)
        self.stats = {
            "total_updates": 0,
            "total_files_processed": 0,
            "total_chunks_added": 0,
            "total_errors": 0,
            "last_update": None,
            "last_error": None
        }
        self._load_stats()

    def _load_stats(self):
        """Загрузка статистики"""
        stats_file = Path(self.config.INDEX_DIR) / "update_stats.json"
        if stats_file.exists():
            with open(stats_file, 'r', encoding='utf-8') as f:
                self.stats = json.load(f)

    def _save_stats(self):
        """Сохранение статистики"""
        stats_file = Path(self.config.INDEX_DIR) / "update_stats.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(self.stats, f, indent=2)

    def _log_update(self,
                    files_processed: int,
                    chunks_added: int,
                    duplicates: int,
                    errors: int,
                    duration: float):
        """Логирование обновления"""

        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "files_processed": files_processed,
            "chunks_added": chunks_added,
            "duplicates": duplicates,
            "errors": errors,
            "duration_seconds": round(duration, 2),
            "total_chunks": self.index.get_stats()["total_chunks"],
            "total_vectors": self.index.get_stats()["total_vectors"]
        }

        # Сохраняем в JSON лог
        log_file = Path(".\\logs") / f"update_{datetime.now().strftime('%Y%m')}.json"
        logs = []
        if log_file.exists():
            with open(log_file, 'r', encoding='utf-8') as f:
                logs = json.load(f)

        logs.append(log_entry)

        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)

        # Обновляем статистику
        self.stats["total_updates"] += 1
        self.stats["total_files_processed"] += files_processed
        self.stats["total_chunks_added"] += chunks_added
        self.stats["total_errors"] += errors
        self.stats["last_update"] = log_entry["timestamp"]
        self._save_stats()

        # Вывод в лог
        logger.info("\n" + "="*60)
        logger.info("📊 ИТОГИ ОБНОВЛЕНИЯ:")
        logger.info(f"   📄 Файлов обработано: {files_processed}")
        logger.info(f"   🔢 Чанков добавлено: {chunks_added}")
        logger.info(f"   🔁 Дубликатов: {duplicates}")
        logger.info(f"   ❌ Ошибок: {errors}")
        logger.info(f"   ⏱️  Время: {duration:.2f} сек")
        logger.info(f"   📚 Всего чанков в индексе: {log_entry['total_chunks']}")
        logger.info("="*60)

    def run_update(self) -> Dict:
        """Запуск процесса обновления"""

        start_time = time.time()
        logger.info("\n" + "="*60)
        logger.info(f"🚀 ЗАПУСК ОБНОВЛЕНИЯ ИНДЕКСА: {datetime.now().isoformat()}")
        logger.info("="*60)

        files_processed = 0
        chunks_added_total = 0
        duplicates_total = 0
        errors = 0

        # Сканирование локальной папки incoming
        new_files = self.source.scan_incoming_folder()
        logger.info(f"📁 Найдено новых файлов: {len(new_files)}")

        # Обработка каждого файла
        for file_path in new_files:
            try:
                logger.info(f"\n📄 Обработка файла: {file_path.name}")

                # Безопасное чтение файла с определением кодировки
                content = self.source._read_file_safe(file_path)
                if content is None:
                    raise ValueError("Не удалось прочитать файл")

                # Разбиение на чанки
                chunks = self.chunker.split_text(content, file_path.stem)
                logger.info(f"   ✂️ Создано чанков: {len(chunks)}")

                if chunks:
                    # Добавление в индекс
                    added, duplicates = self.index.add_chunks(chunks)

                    chunks_added_total += added
                    duplicates_total += duplicates

                files_processed += 1

                # Помечаем файл как обработанный
                self.source.mark_processed(file_path, success=True)

            except Exception as e:
                logger.error(f"❌ Ошибка обработки {file_path.name}: {e}")
                self.source.mark_processed(file_path, success=False)
                errors += 1

        # Сохранение обновленного индекса
        if files_processed > 0:
            self.index.save()

        # Логирование результатов
        duration = time.time() - start_time
        self._log_update(files_processed, chunks_added_total,
                         duplicates_total, errors, duration)

        return {
            "success": errors == 0,
            "files_processed": files_processed,
            "chunks_added": chunks_added_total,
            "duplicates": duplicates_total,
            "errors": errors,
            "duration": duration,
            "total_chunks": self.index.get_stats()["total_chunks"]
        }

# ==================== MAIN ====================

def main():
    """Основная функция"""

    parser = argparse.ArgumentParser(description='Автоматическое обновление базы знаний')
    parser.add_argument('--once', action='store_true', help='Запустить однократное обновление')

    args = parser.parse_args()

    print("""
╔══════════════════════════════════════════════════════════════╗
║     ЗАДАНИЕ 6: АВТОМАТИЧЕСКОЕ ОБНОВЛЕНИЕ БАЗЫ ЗНАНИЙ       ║
║                                                             ║
║     📁 Источник: папка incoming/                           ║
║     🔄 Инкрементальное обновление                          ║
║     📊 Детальное логирование                               ║
╚══════════════════════════════════════════════════════════════╝
    """)

    # Запуск обновления
    updater = IndexUpdater(config)
    result = updater.run_update()

    if result["success"]:
        print("\n✅ ОБНОВЛЕНИЕ УСПЕШНО ЗАВЕРШЕНО")
    else:
        print("\n⚠️ ОБНОВЛЕНИЕ ЗАВЕРШЕНО С ОШИБКАМИ")

if __name__ == "__main__":
    main()