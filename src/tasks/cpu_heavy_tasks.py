import logging
from src.worker import app
from src.services.mocks.mock_ml import MockMLService
from src.services.mocks.mock_vector_store import MockVectorStoreService

# We no longer need to import from cpu_light_tasks
# from.cpu_light_tasks import evaluate_synthesis_task

logger = logging.getLogger(__name__)


@app.task
def find_memory_task(job_id: str, processed_text: str):
    """Simulates querying the VectorDB using the mock vector store service."""
    logger.info(f"🔎 STARTED find_memory_task for job {job_id}")
    vector_service = MockVectorStoreService()
    mock_context = vector_service.query_similar_documents(processed_text)
    logger.info(f"Job {job_id}: Retrieved mock context: {mock_context}")

    # Call the next task by its full string name
    app.send_task('src.tasks.cpu_heavy_tasks.synthesize_info_task', args=[job_id, processed_text, mock_context])
    return f"Memory search complete for {job_id}"


@app.task
def synthesize_info_task(job_id: str, original_query: str, context: list):
    """Simulates an LLM generating a response using the mock ML service."""
    logger.info(f"🧪 STARTED synthesize_info_task for job {job_id}")
    ml_service = MockMLService()
    mock_response = ml_service.synthesize_response_from_context(original_query, context)
    logger.info(f"Job {job_id}: Synthesized mock response: '{mock_response}'")

    # Call the next task by its full string name
    app.send_task('src.tasks.cpu_light_tasks.evaluate_synthesis_task', args=[job_id, mock_response])
    return f"Synthesis complete for {job_id}"