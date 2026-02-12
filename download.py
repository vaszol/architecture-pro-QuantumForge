import requests
import json
import os
import re
from time import sleep
from html import unescape

def download_wiki_pages():

    # Словарь замен
    terms_map = {
        # Персонажи
        "Neo": "Aeon",
        "Thomas Anderson": "Thomas Anderfield",
        "Morpheus": "Oneiros",
        "Trinity": "Triad",
        "Agent Smith": "Monitor Agent Sigma",
        "The Oracle": "The Prognosticator",
        "The Architect": "The System Architect",
        "Cypher": "Cipher",
        "Niobe": "Naia",
        "Persephone": "Proserpina",
        "Merovingian": "The Curator",
        "Keymaker": "Gatekeeper",
        "Seraph": "Sentinel",
        "The Twins": "The Duplicates",

        # Локации
        "The Matrix": "The Simulacrum",
        "Zion": "Aethelburg",
        "Machine City": "Automaton Metropolis",
        "Nebuchadnezzar": "The Wanderer",
        "Logos": "The Emissary",
        "Mobil Ave": "Transit Corridor",
        "Construct": "Training Simulspace",
        "Real World": "Prime Reality",
        "The Source": "The Core",
        "Power plant": "Energy Nexus",
        "Dozer's kitchen": "The Commissary",
        "The sewers": "The Conduits",
        "The chateau": "The Villa",
        "Club Hel": "Club Erebus",

        # Технологии и концепции
        "Digital rain": "Code cascade",
        "Blue pill": "Stasis capsule",
        "Red pill": "Awakening tablet",
        "Jacking in": "Neural interface",
        "Bullet time": "Chrono-dilation",
        "Residual self image": "Ego manifestation",
        "Deja vu": "Temporal echo",
        "White Rabbit": "Guide signal",
        "There is no spoon": "Perception is malleable",
        "System failure": "Protocol breach",
        "The One": "The Prime Anomaly",
        "Rogue program": "Unauthorized subroutine",
        "Sentinel": "Guardian drone",
        "Operator": "Systems coordinator",
        "Hardline": "Direct uplink",
        "Training program": "Skill imprint",
        "Desert of the Real": "The Nullscape",
        "Upgrade": "Enhancement protocol",
        "Exile": "System outcast",
        "Prophet": "Visionary",

        # Организации
        "The Machines": "The Automata",
        "The Council of Zion": "The Aethelburg Directorate",
        "The Resistance": "The Liberation Front",
        "Agents": "System Monitors",
        "The Twins' organization": "The Duplicates Syndicate",
        "The Merovingian's crew": "The Curator's Collective",
        "The Nebuchadnezzar crew": "The Wanderer Team",
        "The Logos crew": "The Emissary Team",
        "The Caduceus": "The Staffbearers",

        # Общие термины
        "The Matrix": "The Simulacrum",
        "Matrix Reloaded": "Simulacrum: System Overload",
        "Matrix Revolutions": "Simulacrum: Core Reset",
        "Animatrix": "Simulacrum Chronicles",
        "Enter the Matrix": "Access the Simulacrum",
        "Path of Neo": "Journey of Aeon",
        "The Matrix Online": "The Simulacrum Network",
        "Simulacra and Simulation": "Illusions and Emulations"
    }

    # Страницы для скачивания
    pages = [
        "The Matrix",
        "Neo",
        "Morpheus",
        "Trinity",
        "Agent Smith",
        "The Architect",
        "The Oracle",
        "Zion",
        "Sentinel",
        "Nebuchadnezzar",
        "Blue pill",
        "Red pill",
        "Deja vu",
        "Construct",
        "Residual self image",
        "Jacking in",
        "The One",
        "Source",
        "Matrix Reloaded",
        "Matrix Revolutions",
        "Animatrix",
        "Machine City",
        "Power plant",
        "Real World",
        "Exile",
        "Operator",
        "Matrix digital rain",
        "Cypher",
        "Niobe",
        "Persephone",
        "Merovingian",
        "Keymaker",
        "Seraph"
    ]

    # Создаем папки
    os.makedirs("knowledge_base/original", exist_ok=True)
    os.makedirs("knowledge_base/modified", exist_ok=True)

    downloaded = []

    for page in pages:
        # Создаем имя файла из названия
        filename = page.replace(" ", "_")

        # Пропускаем уже скачанные
        if os.path.exists(f"knowledge_base/original/{filename}.txt"):
            print(f"✓ Уже есть: {page}")
            downloaded.append(page)
            continue

        print(f"Пробую: {page}")

        # Параметры API
        params = {
            'action': 'query',
            'format': 'json',
            'titles': page,
            'prop': 'revisions',
            'rvprop': 'content',
            'rvslots': 'main',
            'redirects': True
        }

        try:
            response = requests.get(
                "https://matrix.fandom.com/api.php",
                params=params,
                timeout=15
            )
            data = response.json()

            # Извлекаем wiki-текст
            pages_data = data.get('query', {}).get('pages', {})
            for page_id, page_data in pages_data.items():
                if page_id != '-1':
                    revisions = page_data.get('revisions', [])
                    if revisions:
                        # Получаем wiki-разметку
                        wiki_text = revisions[0].get('slots', {}).get('main', {}).get('*', '')

                        if wiki_text and len(wiki_text) > 100:
                            # Простая очистка wiki-разметки
                            clean_text = clean_wiki_markup(wiki_text)

                            # Сохраняем оригинал
                            with open(f"knowledge_base/original/{filename}.txt", 'w', encoding='utf-8') as f:
                                f.write(f"TITLE: {page}\n\n{clean_text}")

                            # Создаем модифицированную версию
                            modified = clean_text
                            for old, new in terms_map.items():
                                modified = modified.replace(old, new)

                            with open(f"knowledge_base/modified/{filename}.txt", 'w', encoding='utf-8') as f:
                                f.write(f"=== Для RAG тестирования ===\n\nTITLE: {page}\n\n{modified}")

                            downloaded.append(page)
                            print(f"✓ Скачан: {page} ({len(clean_text)} символов)")
                            break
                    else:
                        print(f"✗ Нет ревизий: {page}")
                else:
                    print(f"✗ Страница не найдена: {page}")

            sleep(1.5)  # Пауза

        except Exception as e:
            print(f"✗ Ошибка {page}: {str(e)[:50]}...")

    # Сохраняем термины
    with open("knowledge_base/terms_map.json", 'w', encoding='utf-8') as f:
        json.dump(terms_map, f, indent=2, ensure_ascii=False)

    # Статистика
    print(f"\n{'='*50}")
    print(f"Успешно скачано: {len(downloaded)}/{len(pages)}")

def clean_wiki_markup(text):
    """Очистить wiki-разметку"""
    text = re.sub(r'{{.*?}}', '', text, flags=re.DOTALL)
    text = re.sub(r'\[\[.*?\|?(.*?)\]\]', r'\1', text)
    text = re.sub(r'\[\[(Файл|File):.*?\]\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'<ref.*?>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<ref.*?/>', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'=+.*?=+', '', text)
    text = re.sub(r'\[http.*?\]', '', text)
    text = re.sub(r'__.*?__', '', text)
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        line = line.strip()
        if line and not line.startswith('|') and not line.startswith('!'):
            cleaned_lines.append(line)

    # Сборка обратно
    text = '\n'.join(cleaned_lines)
    text = re.sub(r'\'{2,}', '', text)
    return text

if __name__ == "__main__":
    download_wiki_pages()