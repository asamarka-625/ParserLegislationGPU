# Внешние зависимости
import asyncio
# Внутренние модули
from app.worker_recognition import recognized_main


if __name__ == "__main__":
    asyncio.run(recognized_main())