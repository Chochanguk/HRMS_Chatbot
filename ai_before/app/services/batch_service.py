import asyncio
from app.infrastructure.vectorstore.chroma_store import VectorStoreManager
from app.infrastructure.loaders.file_loader import FileLoader
from app.core.config import settings


class AsyncBatchScheduler:
    def __init__(self, vstore: VectorStoreManager, loader: FileLoader):
        self.vstore = vstore
        self.loader = loader
        self._task: asyncio.Task | None = None

    async def initialize_once(self):
        await self.vstore.initialize_dirs()
        chunks = await self.loader.load_pdfs()
        if chunks:
            await self.vstore.persist_chunks(chunks)

    async def run_forever(self, interval_sec: int = 24 * 60 * 60):
        while True:
            try:
                await self.initialize_once()
            except Exception as e:
                # 로깅만, 실패해도 다음 주기 재시도
                print(f"[Batch] Error: {e}")
            await asyncio.sleep(interval_sec)

    def start(self):
        # 앱 수명주기에서 호출
        self._task = asyncio.create_task(self.run_forever())

    async def close(self):
        await self.vstore.close()
        if self._task:
            self._task.cancel()
