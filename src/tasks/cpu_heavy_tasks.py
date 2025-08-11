# In: Synapse-Worker/src/tasks/cpu_heavy_tasks.py

from src.worker import app
# We will import the next task in the chain later
# from.cpu_light_tasks import evaluate_synthesis_task

@app.task
def find_memory_task(job_id: str, processed_text: str):
    print(f"CPU_HEAVY_TASK: Pretending to query VectorDB for job {job_id}.")
    mock_context = "Found a relevant (mocked) document about the topic."
    # Chain to the synthesis step
    # synthesize_info_task.s(job_id, processed_text, mock_context).apply_async()
    return f"Memory search complete for {job_id}"

@app.task
def synthesize_info_task(job_id: str, original_query: str, context: str):
    print(f"CPU_HEAVY_TASK: Pretending to synthesize a response for job {job_id}.")
    mock_response = "This is a mock synthesized response based on the context."
    # Chain to the evaluation step
    # evaluate_synthesis_task.s(job_id, mock_response).apply_async()
    return f"Synthesis complete for {job_id}"