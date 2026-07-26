import os
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # Supabase
    supabase_url: str = ""
    supabase_service_role_key: str = ""
    
    # Model
    model_path: str = "models/resnet18_v1.0.pt"
    model_version: str = "resnet18_v1.0"
    device: str = "cpu"
    
    # App
    host: str = "0.0.0.0"
    port: int = 8000
    upload_dir: str = "uploads"
    max_file_size_mb: int = 10
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
