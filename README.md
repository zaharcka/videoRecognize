# Video Analyzer (FastAPI + YOLO) для Intel N100

Простой REST API для анализа видео и обнаружения объектов с использованием YOLO (Ultralytics). Приложение запускается в Docker и оптимизировано для CPU (Intel N100).

---

## Структура проекта

```
/app
  ├── analyzer.py       # Класс GPUAnalyzer для анализа видео и изображений
  ├── main.py           # FastAPI-приложение
.dockerfileignore
.Dockerfile
postman.json           # Коллекция Postman
requirements.txt       # Python зависимости
```

---

## Функциональность

**POST /analyze**
- Загрузка видео с указанием объектов для обнаружения
- Ограничения: видео ≤ 10 секунд, ≤ 25 МБ
- Параметры анализа:
  - `model` — модель YOLO для анализа (например, "yolov8n")
  - `confidence` — порог детекции объектов
  - `batch_size` — размер батча кадров при анализе видео
  - `frame_skip` — брать каждый N-й кадр
  - `imgsz` — размер кадра для модели
  - `words` — список объектов (классов), которые необходимо обнаружить, например `["person","car"]`
- Возвращает JSON:

```json
{
  "somethingFound": true,
  "found": ["person", "car"]
}
```

**GET /health**
- Проверка состояния сервера

---

## Установка и запуск

### Сборка Docker-образа
```bash
docker build -t video-analyzer .
```

### Запуск контейнера
```bash
docker run -d -p 8000:8000 --name video-analyzer video-analyzer
```

### Проверка состояния
```bash
curl http://localhost:8000/health
```

---

## Пример запроса на анализ видео

```bash
curl -X POST http://localhost:8000/analyze \
  -F "file=@/path/to/video.mp4" \
  -F 'words=["person","car","truck","bus","motorcycle"]' \
  -F 'params={"model":"yolov8n","confidence":2,"batch_size":16,"frame_skip":1,"imgsz":416}'
```

---

## Через Postman

1. Импортировать `postman.json`
2. Выбрать коллекцию **Video Analyzer API**
3. Использовать запрос **Analyze Video**, указав видеофайл и нужные классы объектов

---

## Зависимости

- Python 3.10
- FastAPI 0.95.2
- uvicorn 0.22.0
- ultralytics 8.0.192
- opencv-python-headless 4.7.0.72
- python-multipart 0.0.9
- torch 2.3.0 (CPU)
- torchvision 0.18.0 (CPU)

Все зависимости устанавливаются через Dockerfile.

---

## Особенности

- Оптимизировано для Intel N100 (CPU only)
- Загрузка модели YOLO происходит автоматически при первом запуске (`yolov8n.pt`)
- Поддержка видео и изображений
- Обнаружение объектов в видео пакетами кадров (batch processing)

