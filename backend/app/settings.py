from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PISA_", env_file=".env", extra="ignore")

    data_dir: str = "data"


settings = Settings()

