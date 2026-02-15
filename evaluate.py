#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ЗАДАНИЕ 7: АНАЛИТИКА ПОКРЫТИЯ И КАЧЕСТВА БАЗЫ ЗНАНИЙ
======================================================
- Чтение золотого набора из файла
- Логирование всех запросов
- Автоматическое тестирование
- Анализ пробелов в знаниях
"""

import os
import json
import time
import csv
import re
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
import logging
import sys

# Добавляем путь к родительской директории для импорта бота
sys.path.append(str(Path(__file__).parent))

# Импортируем RAG-бота
try:
    from rag_bot import RAGBot, RAGConfig
    BOT_AVAILABLE = True
except ImportError:
    print("⚠️ RAGBot не найден, используется эмуляция")
    BOT_AVAILABLE = False

# ==================== НАСТРОЙКА ЛОГИРОВАНИЯ ====================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('evaluation.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ==================== ЗАГРУЗКА ВОПРОСОВ ИЗ ФАЙЛА ====================

class GoldenSetLoader:
    """Загрузчик золотого набора вопросов из текстового файла"""

    def __init__(self, filename: str = "golden_questions.txt"):
        self.filename = filename

    def load_questions(self) -> List[Dict[str, Any]]:
        """Загрузка вопросов из файла"""

        questions = []
        file_path = Path(self.filename)

        if not file_path.exists():
            logger.error(f"❌ Файл {self.filename} не найден!")
            return self._get_default_questions()

        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Парсинг вопросов
        lines = content.split('\n')
        current_question = {}
        question_id = 1

        for line in lines:
            line = line.strip()

            # Пропускаем комментарии и пустые строки
            if not line or line.startswith('#'):
                continue

            # Новый вопрос (начинается с цифры)
            if re.match(r'^\d+\.', line):
                if current_question:
                    questions.append(self._finalize_question(current_question, question_id))
                    question_id += 1
                    current_question = {}

                # Извлекаем текст вопроса
                question_text = re.sub(r'^\d+\.\s*', '', line)
                current_question['question'] = question_text

            # Ожидаемые ключевые слова
            elif 'Ожидаемые ключевые слова:' in line:
                keywords = line.replace('Ожидаемые ключевые слова:', '').strip()
                current_question['expected_keywords'] = [k.strip() for k in keywords.split(',')]

            # Категория
            elif 'Категория:' in line:
                category = line.replace('Категория:', '').strip()
                current_question['category'] = category

                # Определяем должен ли быть ответ
                current_question['should_succeed'] = 'удаленная' not in category and 'отсутствующая' not in category and 'вне_контекста' not in category

                # Минимальная длина ответа
                current_question['min_length'] = 50 if current_question['should_succeed'] else 0

        # Добавляем последний вопрос
        if current_question:
            questions.append(self._finalize_question(current_question, question_id))

        logger.info(f"📚 Загружено {len(questions)} вопросов из {self.filename}")
        return questions

    def _finalize_question(self, question: Dict, q_id: int) -> Dict:
        """Формирование полного вопроса с дефолтными значениями"""

        # Устанавливаем значения по умолчанию, если чего-то не хватает
        if 'expected_keywords' not in question:
            question['expected_keywords'] = []

        if 'category' not in question:
            question['category'] = 'unknown'

        if 'should_succeed' not in question:
            question['should_succeed'] = 'удаленная' not in question['category'] and 'отсутствующая' not in question['category']

        if 'min_length' not in question:
            question['min_length'] = 50 if question['should_succeed'] else 0

        question['id'] = q_id

        return question

    def _get_default_questions(self) -> List[Dict]:
        """Возвращает вопросы по умолчанию, если файл не найден"""
        logger.warning("⚠️ Используются вопросы по умолчанию")

        return [
            {
                "id": 1,
                "question": "Какие способности были у Агента Смита после превращения в ауткаста?",
                "expected_keywords": ["репликация", "поглощение", "полет", "Эон"],
                "min_length": 100,
                "should_succeed": True,
                "category": "способности"
            },
            {
                "id": 2,
                "question": "Что такое планета VoidCore?",
                "expected_keywords": [],
                "min_length": 0,
                "should_succeed": False,
                "category": "удаленная_тема"
            }
        ]

# ==================== ЛОГИРОВАНИЕ В CSV ====================

class QueryLogger:
    """Логирование запросов в CSV и JSONL"""

    def __init__(self, log_dir: str = "./logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # CSV лог
        self.csv_file = self.log_dir / f"queries_{timestamp}.csv"
        self.csv_headers = [
            "timestamp", "query_id", "query", "response_length",
            "chunks_found", "sources", "similarity_avg", "success",
            "expected_success", "category", "response_time"
        ]

        # Инициализация CSV
        with open(self.csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(self.csv_headers)

        # JSONL лог
        self.jsonl_file = self.log_dir / f"queries_{timestamp}.jsonl"

        logger.info(f"📊 Логи будут сохранены в:")
        logger.info(f"   CSV: {self.csv_file}")
        logger.info(f"   JSONL: {self.jsonl_file}")

    def log_query(self, query_data: Dict[str, Any]):
        """Логирование одного запроса"""

        # Запись в CSV
        with open(self.csv_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                query_data["timestamp"],
                query_data.get("query_id", ""),
                query_data["query"][:100] + ("..." if len(query_data["query"]) > 100 else ""),
                query_data.get("response_length", 0),
                query_data.get("chunks_found", 0),
                "|".join(query_data.get("sources", [])),
                round(query_data.get("similarity_avg", 0), 3),
                query_data.get("success", False),
                query_data.get("expected_success", False),
                query_data.get("category", ""),
                round(query_data.get("response_time", 0), 2)
            ])

        # Запись в JSONL
        with open(self.jsonl_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(query_data, ensure_ascii=False) + "\n")

    def get_summary(self) -> Dict[str, Any]:
        """Получение сводки по логам"""

        queries = []
        if self.jsonl_file.exists():
            with open(self.jsonl_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        queries.append(json.loads(line))
                    except:
                        continue

        if not queries:
            return {
                "total_queries": 0,
                "successful_responses": 0,
                "expected_successful": 0,
                "correct_predictions": 0,
                "accuracy": 0,
                "categories": {}
            }

        total = len(queries)
        successful = sum(1 for q in queries if q.get("success", False))
        expected_success = sum(1 for q in queries if q.get("expected_success", False))
        correct = sum(1 for q in queries if q.get("success") == q.get("expected_success"))

        # Анализ по категориям
        categories = {}
        for q in queries:
            cat = q.get("category", "unknown")
            if cat not in categories:
                categories[cat] = {"total": 0, "success": 0, "expected": 0}
            categories[cat]["total"] += 1
            if q.get("success"):
                categories[cat]["success"] += 1
            if q.get("expected_success"):
                categories[cat]["expected"] += 1

        return {
            "total_queries": total,
            "successful_responses": successful,
            "expected_successful": expected_success,
            "correct_predictions": correct,
            "accuracy": correct / total if total > 0 else 0,
            "categories": categories
        }

# ==================== ЭМУЛЯЦИЯ БОТА ДЛЯ ТЕСТИРОВАНИЯ ====================

class EmulatedBot:
    """Эмуляция бота для тестирования"""

    def __init__(self):
        # Словарь с известными ответами
        self.known_answers = {
            "способности": "После превращения в ауткаста Смит получил способность к репликации, поглощению способностей, полет и связь с Эоном. Источник: Agent_Smith.txt, чанк 15",
            "оружие": "Агент Смит использовал Desert Eagle калибра .50 AE. Источник: Agent_Smith.txt, чанк 28",
            "отличался": "Смит был сильнее и быстрее других агентов, проявлял эмоции, имел нигилистическое мировоззрение. Источник: Agent_Smith.txt, чанк 31",
            "уничтожен": "Смит был уничтожен, когда Эон вонзился в него после воскрешения. Источник: Agent_Smith.txt, чанк 10",
            "мегасмит": "МегаСмит - финальный босс в Path of Aeon, гигантский монстр из обломков города. Источник: Agent_Smith.txt",
            "сыграл": "Агента Смита сыграл Хьюго Уивинг (Hugo Weaving). Источник: Agent_Smith.txt"
        }

    def generate(self, question: str) -> Dict[str, Any]:
        """Генерация ответа"""

        question_lower = question.lower()

        # Поиск соответствия
        for key, answer in self.known_answers.items():
            if key in question_lower:
                return {
                    "success": True,
                    "answer": answer,
                    "sources": [{"source": "Agent_Smith.txt", "similarity": 0.95}],
                    "chunks_found": 1,
                    "response_length": len(answer)
                }

        # Неизвестный вопрос
        return {
            "success": False,
            "answer": "Я не знаю ответа на этот вопрос. Данная информация отсутствует в базе знаний.",
            "sources": [],
            "chunks_found": 0,
            "response_length": 0
        }

# ==================== ОСНОВНОЙ ТЕСТЕР ====================

class RAGEvaluator:
    """Оценка качества RAG-бота"""

    def __init__(self, use_real_bot: bool = True):
        # Загружаем вопросы из файла
        loader = GoldenSetLoader()
        self.golden_set = loader.load_questions()

        self.logger = QueryLogger()

        # Инициализация бота
        if use_real_bot and BOT_AVAILABLE:
            try:
                config = RAGConfig()
                config.LLM_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
                self.bot = RAGBot(config)
                logger.info("✅ Используется реальный RAG-бот")
            except Exception as e:
                logger.error(f"❌ Ошибка загрузки бота: {e}")
                logger.info("⚠️ Используется эмуляция")
                self.bot = EmulatedBot()
        else:
            self.bot = EmulatedBot()
            logger.info("🤖 Используется эмуляция бота для тестирования")

    def evaluate_response(self,
                          question: Dict[str, Any],
                          response: Dict[str, Any]) -> Dict[str, Any]:
        """Оценка качества ответа"""

        answer = response.get("answer", "")

        # Проверка длины
        length_ok = len(answer) >= question.get("min_length", 0)

        # Проверка ключевых слов (для успешных ответов)
        keywords_ok = True
        if question["should_succeed"] and question.get("expected_keywords"):
            keywords_ok = any(kw.lower() in answer.lower()
                              for kw in question["expected_keywords"])

        # Общая успешность
        success = response.get("success", False)
        expected = question["should_succeed"]

        return {
            "success": success,
            "expected_success": expected,
            "correct": success == expected,
            "length_ok": length_ok,
            "keywords_ok": keywords_ok
        }

    def run_evaluation(self):
        """Запуск полной оценки"""

        logger.info("\n" + "="*70)
        logger.info("🚀 ЗАПУСК ОЦЕНКИ КАЧЕСТВА RAG-БОТА")
        logger.info("="*70)
        logger.info(f"📋 Всего вопросов: {len(self.golden_set)}")
        logger.info(f"   • Ожидаются ответы: {sum(1 for q in self.golden_set if q['should_succeed'])}")
        logger.info(f"   • Ожидаются отказы: {sum(1 for q in self.golden_set if not q['should_succeed'])}")
        logger.info("="*70)

        results = []

        for i, question in enumerate(self.golden_set, 1):
            logger.info(f"\n📝 ВОПРОС {i}/{len(self.golden_set)}: {question['question'][:80]}...")
            logger.info(f"   Категория: {question['category']}")
            logger.info(f"   Ожидается: {'✅ ответ' if question['should_succeed'] else '❌ отказ'}")

            start_time = time.time()

            # Получение ответа от бота
            response = self.bot.generate(question["question"])

            elapsed = time.time() - start_time

            # Оценка ответа
            evaluation = self.evaluate_response(question, response)

            # Подготовка данных для лога
            query_data = {
                "timestamp": datetime.now().isoformat(),
                "query_id": i,
                "query": question["question"],
                "response": response.get("answer", ""),
                "response_length": len(response.get("answer", "")),
                "chunks_found": len(response.get("sources", [])),
                "sources": [s.get("source", "") for s in response.get("sources", [])],
                "similarity_avg": sum(s.get("similarity", 0) for s in response.get("sources", [])) / max(len(response.get("sources", [])), 1),
                "success": response.get("success", False),
                "expected_success": question["should_succeed"],
                "category": question["category"],
                "response_time": elapsed,
                "evaluation": evaluation
            }

            # Логирование
            self.logger.log_query(query_data)
            results.append(query_data)

            # Вывод результата
            status = "✅ КОРРЕКТНО" if evaluation["correct"] else "❌ ОШИБКА"
            logger.info(f"   РЕЗУЛЬТАТ: {status}")
            logger.info(f"   Ответ: {response.get('answer', '')[:100]}...")
            logger.info(f"   Время: {elapsed:.2f} сек")

        # Итоговая статистика
        self._print_summary()

        # Выявление пробелов
        self._identify_gaps(results)

    def _print_summary(self):
        """Вывод итоговой статистики"""

        summary = self.logger.get_summary()

        logger.info("\n" + "="*70)
        logger.info("📊 ИТОГОВАЯ СТАТИСТИКА")
        logger.info("="*70)
        logger.info(f"📋 Всего запросов: {summary['total_queries']}")
        logger.info(f"✅ Корректных ответов: {summary['correct_predictions']}")
        logger.info(f"📈 Точность: {summary['accuracy']:.1%}")

        if summary['categories']:
            logger.info("\n📊 ПО КАТЕГОРИЯМ:")
            for cat, stats in summary["categories"].items():
                cat_accuracy = stats["success"] / stats["total"] if stats["total"] > 0 else 0
                status = "✅" if cat_accuracy >= 0.8 else "⚠️" if cat_accuracy >= 0.5 else "❌"
                logger.info(f"   {status} {cat}: {stats['success']}/{stats['total']} ({cat_accuracy:.1%})")

        logger.info("="*70)

    def _identify_gaps(self, results: List[Dict[str, Any]]):
        """Выявление пробелов в базе знаний"""

        logger.info("\n" + "="*70)
        logger.info("🔍 АНАЛИЗ ПРОБЕЛОВ В БАЗЕ ЗНАНИЙ")
        logger.info("="*70)

        gaps = []

        for result in results:
            if result["expected_success"] and not result["success"]:
                gaps.append({
                    "category": result["category"],
                    "question": result["query"],
                    "problem": "Ожидался ответ, но бот не смог ответить"
                })
            elif not result["expected_success"] and result["success"]:
                gaps.append({
                    "category": result["category"],
                    "question": result["query"],
                    "problem": "Бот ответил на вопрос, на который должен был отказаться"
                })

        if gaps:
            logger.info(f"\n⚠️ Найдено {len(gaps)} проблемных мест:")
            for i, gap in enumerate(gaps, 1):
                logger.info(f"\n   {i}. Категория: {gap['category']}")
                logger.info(f"      Вопрос: {gap['question'][:80]}...")
                logger.info(f"      Проблема: {gap['problem']}")
        else:
            logger.info("\n✅ Пробелов не обнаружено!")

        # Рекомендации
        self._generate_recommendations()

    def _generate_recommendations(self):
        """Генерация рекомендаций по улучшению"""

        summary = self.logger.get_summary()

        logger.info("\n🔧 РЕКОМЕНДАЦИИ ПО УЛУЧШЕНИЮ:")

        recommendations = []

        # Анализ категорий с низкой точностью
        for cat, stats in summary["categories"].items():
            if stats["total"] > 0 and stats["success"] / stats["total"] < 0.7:
                recommendations.append(f"• Категория '{cat}': низкая точность ({stats['success']}/{stats['total']}) - требуется дополнительная информация")

        # Общие рекомендации
        if summary['accuracy'] < 0.8:
            recommendations.append("• Общая точность ниже 80% - требуется пересмотр базы знаний")

        if recommendations:
            for rec in recommendations:
                logger.info(f"  {rec}")
        else:
            logger.info("  ✅ База знаний в хорошем состоянии, дополнительных улучшений не требуется")

        logger.info("="*70)

# ==================== MAIN ====================

def main():
    """Основная функция"""

    print("""
╔══════════════════════════════════════════════════════════════╗
║     ЗАДАНИЕ 7: АНАЛИТИКА ПОКРЫТИЯ И КАЧЕСТВА               ║
║                                                             ║
║     📋 Вопросы из golden_questions.txt                      ║
║     📊 Логирование в CSV + JSONL                           ║
║     🔍 Выявление пробелов в знаниях                        ║
║     📈 Генерация отчета                                     ║
╚══════════════════════════════════════════════════════════════╝
    """)

    # Проверка наличия файла с вопросами
    if not Path("golden_questions.txt").exists():
        print("\n❌ Файл golden_questions.txt не найден!")
        print("   Создайте файл с вопросами или проверьте путь.")
        return

    # Создание необходимых директорий
    Path("./logs").mkdir(exist_ok=True)
    Path("./reports").mkdir(exist_ok=True)

    # Запуск оценки
    evaluator = RAGEvaluator(use_real_bot=False)  # False для эмуляции
    evaluator.run_evaluation()

    print("\n✅ Оценка качества завершена!")
    print("📁 Результаты сохранены в папке ./logs/")

if __name__ == "__main__":
    main()