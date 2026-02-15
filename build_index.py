#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ЗАДАНИЕ 3: СОЗДАНИЕ ВЕКТОРНОГО ИНДЕКСА БАЗЫ ЗНАНИЙ
================================================
Реализация на Python для Windows
- Модель эмбеддингов: all-MiniLM-L6-v2
- Векторная БД: FAISS
- Сплиттер: RecursiveCharacterTextSplitter (LangChain)

База знаний: .\knowledge_base\modified\Agent_Smith.txt
"""

import os
import json
import pickle
import time
import hashlib
import warnings
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import re

warnings.filterwarnings('ignore')

# ==================== ИСПРАВЛЕННЫЕ ИМПОРТЫ ====================
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    except ImportError:
        print("⚠️ LangChain сплиттер не доступен, использую встроенную реализацию")
        RecursiveCharacterTextSplitter = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("❌ Ошибка: Не удалось импортировать SentenceTransformer")
    print("   Установите: pip install sentence-transformers")
    SentenceTransformer = None

try:
    import faiss
except ImportError:
    print("❌ Ошибка: Не удалось импортировать faiss")
    print("   Установите: pip install faiss-cpu")
    faiss = None

import numpy as np
from tqdm import tqdm

# ==================== КОНФИГУРАЦИЯ ДЛЯ WINDOWS ====================

@dataclass
class Config:
    """Конфигурация индекса для Windows"""

    # Windows пути
    DOCS_PATH: str = ".\\knowledge_base\\modified"
    INDEX_DIR: str = ".\\vector_index_faiss"

    # Модель эмбеддингов
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384

    # Параметры чанков
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    MIN_CHUNK_SIZE: int = 100

    # Параметры поиска
    TOP_K: int = 5
    MIN_SCORE: float = 0.3

    # Индекс
    FAISS_INDEX_TYPE: str = "Flat"

    def __post_init__(self):
        # Конвертируем строки в Path объекты
        self.DOCS_PATH = Path(self.DOCS_PATH)
        self.INDEX_DIR = Path(self.INDEX_DIR)

        # Создаем директорию для индекса
        self.INDEX_DIR.mkdir(exist_ok=True, parents=True)

        # Абсолютные пути для отладки
        self.ABS_DOCS_PATH = self.DOCS_PATH.absolute()
        self.ABS_INDEX_DIR = self.INDEX_DIR.absolute()

# ==================== МОДЕЛЬ ЭМБЕДДИНГОВ ====================

class EmbeddingModel:
    """Модель эмбеддингов: all-MiniLM-L6-v2"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.dimension = 384
        self.model = None

        if SentenceTransformer is None:
            raise ImportError("sentence-transformers не установлен")

    def load(self):
        """Загрузка модели"""
        print(f"📦 Загрузка модели {self.model_name}...")
        start = time.time()
        self.model = SentenceTransformer(self.model_name)
        print(f"   ✅ Загружена за {time.time() - start:.2f} сек")
        print(f"   📏 Размерность эмбеддингов: {self.dimension}")
        print(f"   🔗 Репозиторий: https://huggingface.co/sentence-transformers/{self.model_name}")

    def embed(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if self.model is None:
            self.load()

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embeddings

    def embed_single(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

# ==================== ТЕКСТОВЫЙ СПЛИТТЕР ====================

class DocumentChunker:
    """Разбиение документов на чанки"""

    def __init__(self,
                 chunk_size: int = 1000,
                 chunk_overlap: int = 200,
                 min_chunk_size: int = 100):

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.use_custom = RecursiveCharacterTextSplitter is None

        if not self.use_custom:
            self.splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", ". ", " ", ""],
                keep_separator=True
            )

    def clean_text(self, text: str) -> str:
        """Очистка текста от технических маркеров"""
        # Удаляем маркеры файлов
        text = re.sub(r'\[file name\]:.*?\[file content (begin|end)\]', '', text, flags=re.DOTALL)
        text = re.sub(r'===.*?===', '', text, flags=re.DOTALL)
        text = re.sub(r'TITLE:.*?\n', '', text)
        text = re.sub(r'File:.*?\.(jpg|png|JPG|PNG).*?\n', '', text)
        text = re.sub(r'\|\w+.*?\|', '', text)
        text = re.sub(r'\[\[.*?\]\]', '', text)
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text.strip()

    def split_text_custom(self, text: str) -> List[str]:
        """Встроенная реализация разбиения текста"""
        chunks = []
        current_chunk = ""

        # Разбиваем на абзацы
        paragraphs = text.split('\n\n')

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(current_chunk) + len(para) + 2 <= self.chunk_size:
                current_chunk += para + "\n\n"
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())

                # Добавляем перекрытие
                if self.chunk_overlap > 0 and chunks:
                    last_chunk = chunks[-1]
                    overlap_size = min(self.chunk_overlap, len(last_chunk))
                    overlap_text = last_chunk[-overlap_size:] if overlap_size > 0 else ""
                    current_chunk = overlap_text + "\n\n" + para + "\n\n"
                else:
                    current_chunk = para + "\n\n"

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def split_document(self,
                       text: str,
                       source: str,
                       file_path: str) -> List[Dict[str, Any]]:
        """Разбивает документ на чанки с метаданными"""

        # Очистка текста
        clean_text = self.clean_text(text)
        if not clean_text:
            return []

        # Разбиение на чанки
        if self.use_custom:
            raw_chunks = self.split_text_custom(clean_text)
        else:
            raw_chunks = self.splitter.split_text(clean_text)

        chunks = []
        char_position = 0

        for idx, chunk_text in enumerate(raw_chunks):
            if len(chunk_text) < self.min_chunk_size:
                continue

            chunk_id = f"{source}_chunk_{idx}"
            preview = chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text

            chunk = {
                "id": chunk_id,
                "source": source,
                "file_path": str(file_path),  # Сохраняем как строку
                "content": chunk_text,
                "content_preview": preview,
                "chunk_index": idx,
                "total_chunks": len(raw_chunks),
                "char_start": char_position,
                "char_end": char_position + len(chunk_text),
                "char_count": len(chunk_text),
                "word_count": len(chunk_text.split()),
                "created_at": datetime.now().isoformat()
            }

            chunks.append(chunk)
            char_position += len(chunk_text) + 1

        return chunks

# ==================== ВЕКТОРНЫЙ ИНДЕКС FAISS ====================

class FAISSWrapper:
    """Обертка для FAISS индекса"""

    def __init__(self, dimension: int, index_type: str = "Flat"):
        if faiss is None:
            raise ImportError("faiss не установлен")

        self.dimension = dimension
        self.index_type = index_type
        self.index = None
        self.id_to_idx = {}
        self.idx_to_id = {}

    def create_index(self):
        if self.index_type == "Flat":
            self.index = faiss.IndexFlatL2(self.dimension)
        elif self.index_type == "IVF":
            quantizer = faiss.IndexFlatL2(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, 100)
            self.index.nprobe = 10
        elif self.index_type == "HNSW":
            self.index = faiss.IndexHNSWFlat(self.dimension, 32)
        else:
            raise ValueError(f"Unknown index type: {self.index_type}")

    def add(self, embeddings: np.ndarray, chunk_ids: List[str]):
        if self.index is None:
            self.create_index()

        if self.index_type == "IVF" and not self.index.is_trained:
            self.index.train(embeddings)

        start_idx = self.index.ntotal
        self.index.add(embeddings)

        for i, chunk_id in enumerate(chunk_ids):
            idx = start_idx + i
            self.id_to_idx[chunk_id] = idx
            self.idx_to_id[idx] = chunk_id

    def search(self,
               query_embedding: np.ndarray,
               top_k: int = 5) -> List[Tuple[str, float]]:

        if self.index is None or self.index.ntotal == 0:
            return []

        distances, indices = self.index.search(
            query_embedding.reshape(1, -1),
            min(top_k, self.index.ntotal)
        )

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx in self.idx_to_id:
                similarity = 1.0 / (1.0 + float(dist))
                results.append((self.idx_to_id[idx], similarity))

        return results

    def save(self, path: Path):
        if self.index is not None:
            faiss.write_index(self.index, str(path / "faiss.index"))

        with open(path / "mapping.json", "w", encoding="utf-8") as f:
            json.dump({
                "id_to_idx": self.id_to_idx,
                "idx_to_id": self.idx_to_id
            }, f, indent=2)

    def load(self, path: Path) -> bool:
        index_file = path / "faiss.index"
        if index_file.exists():
            self.index = faiss.read_index(str(index_file))

        mapping_file = path / "mapping.json"
        if mapping_file.exists():
            with open(mapping_file, "r", encoding="utf-8") as f:
                mapping = json.load(f)
                self.id_to_idx = mapping["id_to_idx"]
                self.idx_to_id = {int(k): v for k, v in mapping["idx_to_id"].items()}

            self.dimension = self.index.d
            return True
        return False

# ==================== ВЕКТОРНЫЙ ИНДЕКС ====================

class VectorIndex:
    """Векторный индекс на базе FAISS и sentence-transformers"""

    def __init__(self, config: Config):
        self.config = config

        # Проверка зависимостей
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers не установлен")
        if faiss is None:
            raise ImportError("faiss не установлен")

        # Компоненты
        self.embedding_model = EmbeddingModel(config.EMBEDDING_MODEL)
        self.chunker = DocumentChunker(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            min_chunk_size=config.MIN_CHUNK_SIZE
        )
        self.index = FAISSWrapper(
            dimension=config.EMBEDDING_DIM,
            index_type=config.FAISS_INDEX_TYPE
        )

        # Данные
        self.chunks: List[Dict[str, Any]] = []
        self.documents: Dict[str, Any] = {}
        self.stats: Dict[str, Any] = {}

    def build_from_directory(self) -> Dict[str, Any]:
        """Построение индекса из директории с документами"""

        print("\n" + "=" * 70)
        print("📚 ПОСТРОЕНИЕ ВЕКТОРНОГО ИНДЕКСА")
        print("=" * 70)
        print(f"📂 Директория документов: {self.config.DOCS_PATH}")
        print(f"💾 Директория индекса: {self.config.INDEX_DIR}")
        print("-" * 70)

        start_time = time.time()

        # 1. Загрузка документов
        docs_path = self.config.DOCS_PATH
        if not docs_path.exists():
            raise FileNotFoundError(f"Директория не найдена: {docs_path.absolute()}")

        txt_files = list(docs_path.glob("*.txt"))
        print(f"📁 Найдено файлов: {len(txt_files)}")

        if not txt_files:
            print("❌ Нет .txt файлов в директории")
            return {}

        # 2. Загрузка модели эмбеддингов
        self.embedding_model.load()

        # 3. Обработка файлов
        all_chunks = []
        all_texts = []
        all_chunk_ids = []

        for file_idx, file_path in enumerate(txt_files, 1):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                filename = file_path.stem
                print(f"\n[{file_idx}/{len(txt_files)}] Обработка: {filename}")

                # ИСПРАВЛЕНИЕ: сохраняем относительный путь как строку
                # Получаем относительный путь от текущей рабочей директории
                try:
                    rel_path = file_path.relative_to(Path.cwd())
                except ValueError:
                    # Если не получается, сохраняем абсолютный путь
                    rel_path = file_path

                # Разбиение на чанки
                chunks = self.chunker.split_document(
                    content,
                    filename,
                    str(rel_path)  # Сохраняем как строку
                )

                print(f"   └─ Создано чанков: {len(chunks)}")

                # Сохраняем чанки
                for chunk in chunks:
                    all_chunks.append(chunk)
                    all_texts.append(chunk["content"])
                    all_chunk_ids.append(chunk["id"])

                # Информация о документе
                self.documents[filename] = {
                    "file_path": str(rel_path),
                    "total_chunks": len(chunks),
                    "total_chars": len(content),
                    "total_words": len(content.split()),
                    "processed_at": datetime.now().isoformat()
                }

            except Exception as e:
                print(f"   ❌ Ошибка: {e}")
                import traceback
                traceback.print_exc()

        self.chunks = all_chunks

        if not all_texts:
            print("❌ Нет текстов для индексации")
            return {}

        # 4. Генерация эмбеддингов
        print(f"\n🧠 Генерация эмбеддингов для {len(all_texts)} чанков...")
        embeddings = self.embedding_model.embed(all_texts)

        # 5. Создание FAISS индекса
        print(f"📊 Создание FAISS индекса ({self.config.FAISS_INDEX_TYPE})...")
        self.index.add(embeddings, all_chunk_ids)

        # 6. Статистика
        build_time = time.time() - start_time

        self.stats = {
            "created_at": datetime.now().isoformat(),
            "embedding_model": self.config.EMBEDDING_MODEL,
            "embedding_dimension": self.config.EMBEDDING_DIM,
            "embedding_source": f"https://huggingface.co/sentence-transformers/{self.config.EMBEDDING_MODEL}",
            "chunk_size": self.config.CHUNK_SIZE,
            "chunk_overlap": self.config.CHUNK_OVERLAP,
            "total_documents": len(self.documents),
            "total_chunks": len(self.chunks),
            "total_characters": sum(c["char_count"] for c in self.chunks),
            "total_words": sum(c["word_count"] for c in self.chunks),
            "build_time_seconds": round(build_time, 2),
            "chunks_per_second": round(len(self.chunks) / build_time, 2) if build_time > 0 else 0,
            "average_chunk_size_chars": round(sum(c["char_count"] for c in self.chunks) / len(self.chunks)) if self.chunks else 0,
            "average_chunk_size_words": round(sum(c["word_count"] for c in self.chunks) / len(self.chunks)) if self.chunks else 0,
            "faiss_index_type": self.config.FAISS_INDEX_TYPE,
            "faiss_index_size": self.index.index.ntotal if self.index.index else 0,
            "docs_path": str(self.config.DOCS_PATH),
            "index_path": str(self.config.INDEX_DIR)
        }

        # 7. Вывод статистики
        print("\n" + "-" * 70)
        print("✅ ИНДЕКС УСПЕШНО ПОСТРОЕН")
        print("-" * 70)
        print("📊 СТАТИСТИКА:")
        print(f"   📁 Документов: {self.stats['total_documents']}")
        print(f"   🔢 Чанков: {self.stats['total_chunks']}")
        print(f"   📝 Символов: {self.stats['total_characters']:,}")
        print(f"   📝 Слов: {self.stats['total_words']:,}")
        print(f"   📏 Средний размер чанка: {self.stats['average_chunk_size_chars']} символов")
        print(f"   ⏱️  Время построения: {self.stats['build_time_seconds']} сек")
        print(f"   🚀 Скорость: {self.stats['chunks_per_second']} чанков/сек")
        print(f"   🧠 Модель: {self.stats['embedding_model']}")
        print(f"   📏 Размерность: {self.stats['embedding_dimension']}")
        print(f"   📊 Тип индекса: {self.stats['faiss_index_type']}")
        print("-" * 70)

        return self.stats

    def save(self):
        """Сохранение индекса на диск"""
        print("\n💾 Сохранение индекса...")

        # Сохраняем FAISS индекс
        self.index.save(self.config.INDEX_DIR)

        # Сохраняем чанки
        with open(self.config.INDEX_DIR / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

        # Сохраняем документы
        with open(self.config.INDEX_DIR / "documents.json", "w", encoding="utf-8") as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)

        # Сохраняем статистику
        with open(self.config.INDEX_DIR / "stats.json", "w", encoding="utf-8") as f:
            json.dump(self.stats, f, ensure_ascii=False, indent=2)

        # Сохраняем конфигурацию
        with open(self.config.INDEX_DIR / "config.json", "w", encoding="utf-8") as f:
            json.dump(asdict(self.config), f, ensure_ascii=False, indent=2, default=str)

        print(f"   ✅ Индекс сохранен в: {self.config.INDEX_DIR.absolute()}")

        # Размер файлов
        total_size = sum(f.stat().st_size for f in self.config.INDEX_DIR.glob("*") if f.is_file())
        print(f"   💾 Размер: {total_size / 1024:.1f} KB")

    def load(self) -> bool:
        """Загрузка индекса с диска"""
        if not self.config.INDEX_DIR.exists():
            return False

        try:
            # Загружаем FAISS индекс
            if not self.index.load(self.config.INDEX_DIR):
                return False

            # Загружаем чанки
            chunks_file = self.config.INDEX_DIR / "chunks.json"
            if chunks_file.exists():
                with open(chunks_file, "r", encoding="utf-8") as f:
                    self.chunks = json.load(f)

            # Загружаем документы
            docs_file = self.config.INDEX_DIR / "documents.json"
            if docs_file.exists():
                with open(docs_file, "r", encoding="utf-8") as f:
                    self.documents = json.load(f)

            # Загружаем статистику
            stats_file = self.config.INDEX_DIR / "stats.json"
            if stats_file.exists():
                with open(stats_file, "r", encoding="utf-8") as f:
                    self.stats = json.load(f)

            print(f"📂 Загружен индекс из: {self.config.INDEX_DIR.absolute()}")
            print(f"   ✅ Чанков: {len(self.chunks)}")
            print(f"   ✅ Документов: {len(self.documents)}")

            return True

        except Exception as e:
            print(f"❌ Ошибка загрузки индекса: {e}")
            return False

    def search(self,
               query: str,
               top_k: int = None,
               min_score: float = None) -> List[Dict[str, Any]]:
        """Поиск по индексу"""

        if not self.chunks:
            print("❌ Индекс пуст")
            return []

        top_k = top_k or self.config.TOP_K
        min_score = min_score or self.config.MIN_SCORE

        print(f"\n🔍 Поиск: '{query}'")
        print(f"   Всего чанков: {len(self.chunks)}")

        # Эмбеддинг запроса
        query_embedding = self.embedding_model.embed_single(query)

        # Поиск в FAISS
        results = self.index.search(query_embedding, top_k * 2)

        # Формирование результатов
        search_results = []
        seen_contents = set()

        # Создаем словарь для быстрого доступа к чанкам
        chunk_dict = {chunk["id"]: chunk for chunk in self.chunks}

        for chunk_id, similarity in results:
            if similarity < min_score:
                continue

            chunk = chunk_dict.get(chunk_id)
            if not chunk:
                continue

            # Дедупликация
            content_hash = hashlib.md5(chunk["content"][:100].encode()).hexdigest()
            if content_hash in seen_contents:
                continue
            seen_contents.add(content_hash)

            result = {
                "rank": len(search_results) + 1,
                "similarity": round(similarity, 4),
                "chunk_id": chunk["id"],
                "source": chunk["source"],
                "file_path": chunk["file_path"],
                "chunk_index": chunk["chunk_index"] + 1,
                "total_chunks": chunk["total_chunks"],
                "char_position": f"{chunk['char_start']}-{chunk['char_end']}",
                "content": chunk["content"],
                "content_preview": chunk["content_preview"],
                "char_count": chunk["char_count"],
                "word_count": chunk["word_count"]
            }
            search_results.append(result)

            if len(search_results) >= top_k:
                break

        print(f"   Найдено результатов: {len(search_results)}")
        return search_results

# ==================== ТЕСТИРОВАНИЕ ====================

def test_search(index: VectorIndex):
    """Тестирование поиска"""

    test_queries = [
        "Какие способности были у Агента Смита после того как он стал ауткастом?",
        "Как Смит был уничтожен в первый раз?",
        "Что такое МегаСмит в Path of Aeon?",
        "Какое оружие использовал Смит?",
        "Чем Смит отличается от других агентов?"
    ]

    print("\n" + "=" * 70)
    print("🧪 ТЕСТИРОВАНИЕ ПОИСКА")
    print("=" * 70)

    for q_idx, query in enumerate(test_queries, 1):
        print(f"\n{q_idx}. 🔍 Запрос: '{query}'")
        print("-" * 50)

        results = index.search(query, top_k=2, min_score=0.2)

        if results:
            for r in results:
                print(f"   📊 {r['similarity']:.3f} | {r['source']} | Чанк {r['chunk_index']}/{r['total_chunks']}")
                print(f"   📝 {r['content_preview'][:80]}...")
                print()
        else:
            print("   ❌ Результаты не найдены")

def interactive_search(index: VectorIndex):
    """Интерактивный поиск"""

    print("\n" + "=" * 70)
    print("💬 ИНТЕРАКТИВНЫЙ ПОИСК")
    print("=" * 70)
    print("Введите поисковый запрос (или 'exit' для выхода):")

    while True:
        try:
            query = input("\n> ").strip()

            if query.lower() in ['exit', 'quit', 'q', 'выход']:
                break

            if not query:
                continue

            results = index.search(query, top_k=3, min_score=0.15)

            if results:
                print(f"\n📊 Найдено результатов: {len(results)}")

                for i, r in enumerate(results, 1):
                    print(f"\n🏆 РЕЗУЛЬТАТ #{i}")
                    print(f"   📊 Релевантность: {r['similarity']:.4f}")
                    print(f"   📁 Источник: {r['source']}")
                    print(f"   🔢 Чанк: {r['chunk_index']}/{r['total_chunks']}")
                    print(f"\n   📄 {r['content_preview']}")
            else:
                print("❌ Ничего не найдено")

        except KeyboardInterrupt:
            print("\n\n👋 Выход")
            break

# ==================== MAIN ====================

def main():
    """Основная функция"""

    print("""
╔══════════════════════════════════════════════════════════════╗
║     ЗАДАНИЕ 3: СОЗДАНИЕ ВЕКТОРНОГО ИНДЕКСА БАЗЫ ЗНАНИЙ      ║
║                    Реализация на Python для Windows         ║
║                    Модель: all-MiniLM-L6-v2                 ║
║                    Векторная БД: FAISS                      ║
╚══════════════════════════════════════════════════════════════╝
    """)

    # Конфигурация для Windows
    config = Config()

    print(f"\n📁 Текущая директория: {Path.cwd()}")
    print(f"📁 Путь к документам: {config.DOCS_PATH.absolute()}")
    print(f"💾 Путь к индексу: {config.INDEX_DIR.absolute()}")

    # Проверка наличия документов
    if not config.DOCS_PATH.exists():
        print(f"\n❌ Директория не найдена: {config.DOCS_PATH.absolute()}")
        print("   Создайте директорию и поместите туда документы:")
        print(f"   mkdir {config.DOCS_PATH}")
        return

    txt_files = list(config.DOCS_PATH.glob("*.txt"))
    if not txt_files:
        print(f"\n❌ В директории {config.DOCS_PATH} нет .txt файлов")
        return

    print(f"\n📁 Найдено документов: {len(txt_files)}")
    for f in txt_files:
        print(f"   - {f.name}")

    # Проверка зависимостей
    missing_deps = []
    if SentenceTransformer is None:
        missing_deps.append("sentence-transformers")
    if faiss is None:
        missing_deps.append("faiss-cpu")

    if missing_deps:
        print(f"\n❌ Отсутствуют зависимости: {', '.join(missing_deps)}")
        print("   Установите:")
        print("   pip install " + " ".join(missing_deps))
        return

    # Инициализация индекса
    try:
        index = VectorIndex(config)
    except ImportError as e:
        print(f"\n❌ Ошибка инициализации: {e}")
        return

    # Меню
    print("\n" + "=" * 70)
    print("ВЫБЕРИТЕ ДЕЙСТВИЕ:")
    print("1. Построить новый индекс")
    print("2. Загрузить существующий индекс")
    print("3. Протестировать поиск")
    print("4. Интерактивный поиск")
    print("0. Выход")
    print("=" * 70)

    choice = input("\nВаш выбор (0-4): ").strip()

    if choice == "1":
        stats = index.build_from_directory()
        if stats:
            index.save()
            print("\n🔄 Запуск тестирования...")
            test_search(index)
            print("\n💬 Запуск интерактивного поиска...")
            interactive_search(index)

    elif choice == "2":
        if index.load():
            print("\n📊 СТАТИСТИКА ИНДЕКСА:")
            print(f"   📁 Документов: {index.stats.get('total_documents', 0)}")
            print(f"   🔢 Чанков: {index.stats.get('total_chunks', 0)}")
            print(f"   ⏱️  Время построения: {index.stats.get('build_time_seconds', 0)} сек")
            print(f"   🧠 Модель: {index.stats.get('embedding_model', 'N/A')}")

            print("\n🔄 Запуск тестирования...")
            test_search(index)

            print("\n💬 Запуск интерактивного поиска...")
            interactive_search(index)
        else:
            print("❌ Не удалось загрузить индекс")

    elif choice == "3":
        if index.load():
            test_search(index)
        else:
            print("❌ Индекс не найден. Сначала постройте индекс (опция 1)")

    elif choice == "4":
        if index.load():
            interactive_search(index)
        else:
            print("❌ Индекс не найден. Сначала постройте индекс (опция 1)")

    else:
        print("👋 Выход")

if __name__ == "__main__":
    main()