# Create this new file at: Synapse-Worker/src/services/mocks/nlu_service_mock.py

from typing import Dict, Any

class NLUServiceMock:
    """
    A mock implementation of the NLU service.
    It instantly returns a hardcoded intent to simulate the output of the
    NLU process for development and workflow testing.
    """
    def __init__(self):
        print("--- NLUServiceMock Initialized ---")

    async def determine_intent_and_entities(self, text: str) -> Dict[str, Any]:
        """
        Simulates performing NLU on text by always returning a predefined
        intent for testing the RAG pipeline.
        
        Args:
            text (str): The input text (ignored in the mock).

        Returns:
            Dict[str, Any]: A hardcoded dictionary representing a fake NLU result.
        """
        print("MOCK NLU: Returning hardcoded intent 'retrieve information'.")
        return {
            "intent": "retrieve information",
            "confidence": 0.99,
            "entities": ["mock_entity"]
        }