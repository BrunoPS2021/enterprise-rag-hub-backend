import os
from dotenv import load_dotenv

# Carrega variaveis de ambiente definidas no arquivo .env para o ambiente do processo
load_dotenv()


class Settings:
    """Centraliza os parametros de configuracao do Enterprise RAG Hub."""

    # Chave de autenticacao na API da Groq
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

    # Modelo de linguagem usado na geracao de respostas RAG
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

    # Caminho local onde o ChromaDB armazena os vetores e metadados
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

    # Pasta com os documentos internos da empresa em formato Markdown
    DATA_DIR: str = os.getenv("DATA_DIR", "./data")


# Instancia global usada pelos modulos da aplicacao
settings = Settings()