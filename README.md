# Video Analyzer (FastAPI + YOLO) для Intel N100

Простой REST API для анализа видео и обнаружения объектов с использованием YOLO (Ultralytics). Приложение запускается в Docker и оптимизировано для CPU (Intel N100).

---

## Структура проекта

```
/app
  ├── analyzer.py       # Класс VideoAnalyzer для анализа видео и изображений
  ├── main.py           # FastAPI-приложение
.dockerignore
.Dockerfile
postman.json           # Коллекция Postman
requirements.txt       # Python зависимости
```

---

## Функциональность

**POST /analyze**
- Загрузка видео с указанием объектов для обнаружения
- **Ограничения**: видео ≤ 10 секунд, ≤ 25 МБ
- Параметры анализа:
  - `words` — JSON массив объектов (классов) для обнаружения, например `["person","car"]`
  - `batch_size` — размер батча кадров при анализе видео (default: 16)
  - `detection_threshold` — минимальное количество детекций для положительного результата (default: 4)
  - `frame_skip` — обрабатывать каждый N-й кадр (default: 1)
  - `imgsz` — размер кадра для модели (default: 416)
  - `conf` — порог уверенности детекции 0.0-1.0 (default: 0.4)
- Возвращает JSON:

```json
{
  "somethingFound": true,
  "found": [
    {"class": "person", "count": 15},
    {"class": "car", "count": 3}
  ]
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

### Базовый запрос
```bash
curl -X POST http://localhost:8000/analyze \
  -F "file=@/path/to/video.mp4" \
  -F 'words=["person","car"]'
```

### Расширенный запрос с параметрами
```bash
curl -X POST http://localhost:8000/analyze \
  -F "file=@/path/to/video.mp4" \
  -F 'words=["person","car","truck","bus","motorcycle"]' \
  -F 'batch_size=16' \
  -F 'detection_threshold=4' \
  -F 'frame_skip=1' \
  -F 'imgsz=416' \
  -F 'conf=0.4'
```

---

## Через Postman

1. Импортировать `postman.json`
2. Выбрать коллекцию **Video Analyzer API**
3. Использовать запрос **Analyze Video**, указав видеофайл и нужные классы объектов

---

## Зависимости

- Python 3.10
- FastAPI 0.115.0
- uvicorn 0.32.0
- ultralytics 8.3.0
- opencv-python-headless 4.10.0.84
- python-multipart 0.0.12
- torch 2.3.0 (CPU)
- torchvision 0.18.0 (CPU)

Все зависимости устанавливаются через Dockerfile.

---

## Особенности

- Оптимизировано для Intel N100 (CPU only)
- Загрузка модели YOLO происходит автоматически при первом запуске (`yolov8n.pt`)
- Поддержка видео и изображений
- Обнаружение объектов в видео пакетами кадров (batch processing)
- Глобальный экземпляр анализатора для оптимизации производительности
- Возможность переопределения параметров модели для каждого запроса

---

## Доступные классы объектов YOLO

person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, bench, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket, bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake, chair, couch, potted plant, bed, dining table, toilet, tv, laptop, mouse, remote, keyboard, cell phone, microwave, oven, toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear, hair drier, toothbrush
