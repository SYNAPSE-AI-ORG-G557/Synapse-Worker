from celery import Celery
import os

# Use environment variables for configuration, with defaults for local development
broker_url = os.environ.get("CELERY_BROKER_URL", "redis://localhost:6379/0")
result_backend_url = os.environ.get("CELERY_RESULT_BACKEND", "redis://localhost:6379/0")

# Create the Celery application instance
# The 'include' argument is critical: it's a list of modules to import when the worker starts.
# This is how Celery will discover your tasks in their separate files.
app = Celery(
    'synapse_worker',
    broker=broker_url,
    backend=result_backend_url,
    include=[
        'src.tasks.cpu_light_tasks',
        'src.tasks.cpu_heavy_tasks',
        'src.tasks.gpu_heavy_tasks'
    ]
)

# Optional configuration
app.conf.update(
    task_track_started=True,
)