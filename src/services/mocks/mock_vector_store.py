import logging
from typing import List

# Set up a logger for this module
logger = logging.getLogger(__name__)

class MockVectorStoreService:
    """
    A fake, in-memory simulation of the Vector Database service.

    This class provides the same methods as the real Vector Store, but
    returns a hardcoded list of "documents". This allows us to test the
    Retrieval-Augmented Generation (RAG) workflow without needing a real
    vector database like Qdrant or Pinecone.
    """

    def __init__(self):
        logger.info("📚 MockVectorStoreService initialized.")

    def query_similar_documents(self, processed_text: str) -> List[str]:
        """
        Simulates searching for documents similar to the input text.

        It ignores the actual input text and always returns the same
        pre-defined list of fake context strings.
        """
        logger.info(f"MockVectorStoreService: Simulating document search for text: '{processed_text}'")
        return [
            "Found a relevant (mocked) document about the topic.",
            "Another mock document was also found that might be useful."
        ]

    def add_document_to_memory(self, document_text: str):
        """Simulates adding a new document to the vector store."""
        logger.info(f"MockVectorStoreService: Simulating adding document to memory: '{document_text[:50]}...'")
        # In a mock, we don't need to do anything here.
        pass