# app/core/config.py
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # 디렉토리
    DATA_DIR: str = Field(default=str(BASE_DIR / "data"))
    CHROMA_DB_DIR: str = Field(default=str(BASE_DIR / "chromadb"))
    CSV_DIR: str = Field(default=str(BASE_DIR / "chromadb" / "csv_files"))

    # DB
    DB_HOST: str = "localhost"
    DB_PORT: int = 3306
    DB_USER: str = "inflow"
    DB_PASSWORD: str = "inflow"
    DB_NAME: str = "inflowdb"

    # 임베딩(무료 유지)
    HF_EMBEDDING_MODEL: str = "jhgan/ko-sroberta-multitask"

    # === OpenAI로 전환 (LLM만) ===
    OPENAI_API_KEY: str | None = None
    OPENAI_MODEL: str = "gpt-4o-mini"  # 빠르고 가성비 좋음

    # (더 이상 사용 안 함) Ollama
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2:1b"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
