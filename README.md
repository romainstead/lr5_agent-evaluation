# ЛР5. Оценка агента

Окружение Python 3.12 и зависимости `requirements.txt` совпадают с ЛР4. Можно использовать `..\lb4\.venv\Scripts\python.exe` или создать собственное окружение. Запустите сервер по команде ЛР4 (порт 8084, контекст 16384, Qwen3-4B). Из каталога lb5:

```powershell
$python = '..\lb4\.venv\Scripts\python.exe'
& $python checks.py
& $python run.py dev
& $python run.py main
& $python analyze.py
```

При прерывании `run.py main --resume runs/<run_id>` продолжает отсутствующие ключи. Для финальной серии требуется чистое рабочее дерево Git. Артефакты пишутся в `runs/`, MLflow в `mlflow/`.
