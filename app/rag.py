import json
import logging
import time
import os

from app.storage_sync import storage_sync
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings

from app.config import settings


# Configura logger do modulo para rastrear ingestao, busca e geracao
logger = logging.getLogger("enterprise_rag_hub.rag")

# Instrucao rigida do sistema: obriga a IA a responder apenas com base
# nos documentos recuperados e a recusar perguntas fora do contexto.
SYSTEM_PROMPT = """Você é o assistente corporativo oficial do Enterprise RAG Hub.
Responda à pergunta do usuário baseando-se EXCLUSIVAMENTE no contexto fornecido abaixo.
Regras obrigatórias:
1. Não use conhecimento externo nem faça suposições fora do contexto.
2. Se a informação não estiver no contexto, responda exatamente: "Não encontrei essa informação na base documental cadastrada."
3. Seja claro, objetivo e cite os arquivos de origem quando relevante.

Contexto:
{context}
"""

# Extensoes suportadas pela camada de ingestao multi-formato
SUPPORTED_EXTENSIONS = {
    ".md",
    ".txt",
    ".json",
    ".docx",
    ".pdf",
    ".csv",
    ".xlsx",
    ".png",
    ".jpg",
    ".jpeg",
}


class RAGEngine:
    """Motor principal de RAG: faz ingestao multi-formato, busca vetorial e geracao."""

    def __init__(
        self,
        embeddings: Embeddings | None = None,
        llm: Any | None = None,
    ) -> None:
        """Inicializa embeddings, banco vetorial (ChromaDB), LLM e prompt."""
        self.embeddings: Embeddings = embeddings or self._create_default_embeddings()

        # Abre ou cria a colecao persistente no disco
        self.vectorstore = self._create_vectorstore()

        # Configura o modelo de chat compativel com OpenAI API apontando para a Groq
        self.llm = llm or ChatOpenAI(
            api_key=settings.GROQ_API_KEY,
            base_url="https://api.groq.com/openai/v1",
            model=settings.GROQ_MODEL,
            temperature=0.1,
        )

        # Monta o template de mensagens separando diretrizes e pergunta do usuario
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "{question}"),
            ]
        )

    @staticmethod
    def _create_default_embeddings() -> Embeddings:
        """Cria embeddings via API do Google Gemini usando chave configurada no ambiente."""
        gemini_api_key = (
            os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
        ).strip()
        if not gemini_api_key:
            raise ValueError(
                "GOOGLE_API_KEY ou GEMINI_API_KEY nao configurada para gerar embeddings."
            )
        return GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=gemini_api_key,
        )

    def _create_vectorstore(self) -> Chroma:
        """Cria ou reabre a colecao persistente 'enterprise_docs' no ChromaDB."""
        return Chroma(
            collection_name="enterprise_docs",
            embedding_function=self.embeddings,
            persist_directory=settings.CHROMA_PERSIST_DIR,
        )

    def _reset_vectorstore(self, sync: bool = True) -> None:
        """Limpa a colecao logica sem apagar arquivos fisicos travados no Windows."""
        # Remove apenas a colecao gerenciada pelo Chroma para evitar WinError 32
        self.vectorstore.delete_collection()

        # Recria a colecao vazia pronta para novos chunks
        self.vectorstore = self._create_vectorstore()

        if sync:
            storage_sync.push_snapshot(
                data_dir=settings.DATA_DIR,
                chroma_dir=settings.CHROMA_PERSIST_DIR,
            )

    def _format_json_node(self, data: Any, prefix: str = "") -> list[str]:
        """Converte estruturas JSON (dicionarios/listas) em linhas legiveis para indexacao."""
        lines: list[str] = []
        if isinstance(data, dict):
            for key, value in data.items():
                label = f"{prefix}.{key}" if prefix else str(key)
                lines.extend(self._format_json_node(value, label))
        elif isinstance(data, list):
            for idx, item in enumerate(data):
                label = f"{prefix}[{idx}]"
                lines.extend(self._format_json_node(item, label))
        else:
            lines.append(f"{prefix}: {data}")
        return lines

    def _load_single_file(self, file_path: Path) -> list[Document]:
        """Extrai texto estruturado de um arquivo conforme sua extensao e retorna Documents."""
        ext = file_path.suffix.lower()
        base_meta = {"source": str(file_path), "format": ext.lstrip(".")}

        # 1. Markdown e texto puro: leitura direta em UTF-8
        if ext in {".md", ".txt"}:
            content = file_path.read_text(encoding="utf-8", errors="replace").strip()
            return [Document(page_content=content, metadata=base_meta)] if content else []

        # 2. JSON: transforma chaves e valores em linhas claras para melhorar a busca semantica
        if ext == ".json":
            raw_data = json.loads(file_path.read_text(encoding="utf-8", errors="replace"))
            formatted = "\n".join(self._format_json_node(raw_data)).strip()
            return [Document(page_content=formatted, metadata=base_meta)] if formatted else []

        # 3. Word (.docx): extrai paragrafos e linhas de tabelas
        if ext == ".docx":
            try:
                import docx  # type: ignore
            except ImportError:
                logger.warning("Pacote 'python-docx' nao instalado; ignorando %s", file_path.name)
                return []

            doc = docx.Document(str(file_path))
            parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
            text = "\n".join(parts).strip()
            return [Document(page_content=text, metadata=base_meta)] if text else []

        # 4. PDF (.pdf): extrai texto pagina a pagina mantendo o numero da pagina nos metadados
        if ext == ".pdf":
            try:
                from pypdf import PdfReader  # type: ignore
            except ImportError:
                logger.warning("Pacote 'pypdf' nao instalado; ignorando %s", file_path.name)
                return []

            reader = PdfReader(str(file_path))
            docs: list[Document] = []
            for page_num, page in enumerate(reader.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    docs.append(
                        Document(
                            page_content=f"[Página {page_num}]\n{page_text}",
                            metadata={**base_meta, "page": page_num},
                        )
                    )
            return docs

        # 5. Planilhas (.csv e .xlsx): converte linhas/abas em texto legivel com metadados
        if ext in {".csv", ".xlsx"}:
            try:
                import pandas as pd  # type: ignore
            except ImportError:
                logger.warning(
                    "Pacotes 'pandas'/'openpyxl' nao instalados; ignorando %s",
                    file_path.name,
                )
                return []

            docs = []
            if ext == ".csv":
                df = pd.read_csv(file_path)
                rows_text = "\n".join(
                    " | ".join(f"{col}: {val}" for col, val in row.items())
                    for _, row in df.iterrows()
                ).strip()
                if rows_text:
                    docs.append(Document(page_content=rows_text, metadata=base_meta))
            else:
                sheets = pd.read_excel(file_path, sheet_name=None)
                for sheet_name, df in sheets.items():
                    rows_text = "\n".join(
                        " | ".join(f"{col}: {val}" for col, val in row.items())
                        for _, row in df.iterrows()
                    ).strip()
                    if rows_text:
                        docs.append(
                            Document(
                                page_content=f"[Aba: {sheet_name}]\n{rows_text}",
                                metadata={**base_meta, "sheet": sheet_name},
                            )
                        )
            return docs

        # 6. Imagens (.png, .jpg, .jpeg): tenta extrair texto via OCR (pytesseract) se disponivel
        if ext in {".png", ".jpg", ".jpeg"}:
            try:
                from PIL import Image  # type: ignore
                import pytesseract  # type: ignore
            except ImportError:
                logger.info(
                    "OCR (Pillow/pytesseract) nao instalado; imagem %s registrada apenas por nome.",
                    file_path.name,
                )
                return [
                    Document(
                        page_content=f"Arquivo de imagem cadastrado na base: {file_path.name}",
                        metadata=base_meta,
                    )
                ]

            ocr_text = pytesseract.image_to_string(Image.open(file_path)).strip()
            final_text = ocr_text or f"Imagem sem texto legivel por OCR: {file_path.name}"
            return [Document(page_content=final_text, metadata=base_meta)]

        return []

    def _load_documents_from_dir(self, path: Path) -> list[Document]:
        """Percorre recursivamente o diretorio e carrega todos os formatos suportados."""
        all_docs: list[Document] = []
        for file_path in sorted(path.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                loaded = self._load_single_file(file_path)
                all_docs.extend(loaded)
            except Exception as exc:
                logger.exception("Falha ao ler arquivo '%s': %s", file_path.name, exc)
        return all_docs

    def ingest_directory(
        self, data_dir: str = settings.DATA_DIR, reset: bool = False
    ) -> dict:
        """Carrega arquivos suportados, fatia em chunks e indexa no ChromaDB."""
        start_time = time.perf_counter()
        path = Path(data_dir)

        # Garante retorno padrao quando a pasta de documentos nao existe
        if not path.exists():
            logger.warning("Diretorio de dados nao encontrado: %s", data_dir)
            return {"files_loaded": 0, "chunks_indexed": 0, "reset_applied": reset}

        # Carrega documentos de todos os formatos suportados em subpastas
        docs = self._load_documents_from_dir(path)

        # Retorna sem alterar a base caso nao existam documentos validos
        if not docs:
            logger.info("Nenhum documento suportado encontrado em: %s", data_dir)
            return {"files_loaded": 0, "chunks_indexed": 0, "reset_applied": reset}

        # Limpa a base antes de inserir quando reset=True e houver documentos
        if reset:
            self._reset_vectorstore(sync=False)
        
        # Divide os textos em blocos com sobreposicao para preservar contexto
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=100,
        )
        chunks = splitter.split_documents(docs)

        # Persiste os novos chunks vetorizados no ChromaDB
        self.vectorstore.add_documents(chunks)

        # Conta arquivos unicos carregados com sucesso
        unique_sources = {d.metadata.get("source") for d in docs if d.metadata.get("source")}
        files_count = len(unique_sources)

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        logger.info(
            "Ingestao concluida | arquivos=%d | chunks=%d | reset=%s | tempo_ms=%.2f",
            files_count,
            len(chunks),
            reset,
            elapsed_ms,
        )

        storage_sync.push_snapshot(
            data_dir=data_dir,
            chroma_dir=settings.CHROMA_PERSIST_DIR,
        )

        return {
            "files_loaded": files_count,
            "chunks_indexed": len(chunks),
            "reset_applied": reset,
        }

    def ask(
        self, question: str, k: int = 4, max_distance: float = 0.90
    ) -> dict:
        """Recupera trechos relevantes dentro do limiar de distancia e gera resposta."""
        start_time = time.perf_counter()

        # Valida configuracao obrigatoria antes de invocar o modelo externo
        if not settings.GROQ_API_KEY.strip():
            raise ValueError("GROQ_API_KEY nao configurada no ambiente ou no arquivo .env.")

        # Busca os trechos mais proximos com score de distancia do ChromaDB
        raw_results = self.vectorstore.similarity_search_with_score(question, k=k)

        # Filtra apenas trechos cuja distancia fique abaixo ou igual ao limiar definido
        filtered_results = [
            (doc, score) for doc, score in raw_results if score <= max_distance
        ]

        # Evita chamar o LLM quando nenhum trecho atende ao limiar de relevancia
        if not filtered_results:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
            logger.info(
                "Pergunta sem contexto relevante | k=%d | max_distance=%.2f | tempo_ms=%.2f",
                k,
                max_distance,
                elapsed_ms,
            )
            return {
                "answer": "Não encontrei essa informação na base documental cadastrada.",
                "sources": [],
            }

        context_parts = []
        sources = []

        # Monta o contexto com os trechos filtrados e deduplica os arquivos de origem
        for doc, _score in filtered_results:
            source_name = Path(doc.metadata.get("source", "desconhecido")).name
            context_parts.append(f"[Fonte: {source_name}]\n{doc.page_content}")
            if source_name not in sources:
                sources.append(source_name)

        context_text = "\n\n---\n\n".join(context_parts)

        # Executa a cadeia prompt -> LLM usando apenas o contexto recuperado
        chain = self.prompt | self.llm
        response = chain.invoke({"context": context_text, "question": question})

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        logger.info(
            "Pergunta respondida | k=%d | filtrados=%d | fontes=%s | tempo_ms=%.2f",
            k,
            len(filtered_results),
            sources,
            elapsed_ms,
        )

        return {
            "answer": response.content,
            "sources": sources,
        }