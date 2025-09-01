# File: src/worker.py

import nest_asyncio # ++ 1. IMPORT ++
nest_asyncio.apply() # ++ 2. APPLY THE PATCH ++
import json
import structlog
from celery import Celery
from kombu import Exchange, Queue
from celery.signals import (
    task_prerun,
    task_postrun,
    after_setup_logger,
    after_setup_task_logger,
    worker_process_init  # 🔹 1. Import the signal
)
from src.core.config import settings
from src.core.logging_config import setup_logging
from src.services.main_service import initialize_ml_service  # 🔹 2. Import the initializer

# ... (Queue, App, and ResilientTask definitions remain the same) ...
# --- Queue and Exchange Definitions ---
default_exchange = Exchange('default', type='direct')
dead_letter_exchange = Exchange('dead_letter_exchange', type='direct')
task_queues = (
    Queue('gpu', default_exchange, routing_key='gpu'),
    Queue('cpu_heavy', default_exchange, routing_key='cpu_heavy'),
    Queue('cpu_light', default_exchange, routing_key='cpu_light'),
    Queue('dead_letter_queue', dead_letter_exchange, routing_key='dead_letter'),
)

# --- App Definition ---
app = Celery(
    "synapse_worker",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=["src.tasks.cpu_light_tasks", "src.tasks.cpu_heavy_tasks", "src.tasks.gpu_heavy_tasks"]
)
app.conf.update(
    task_track_started=True,
    task_queues=task_queues,
    task_default_queue='cpu_light',
    task_default_exchange='default',
    task_default_routing_key='cpu_light',
)
app.conf.task_routes = {
    'src.tasks.gpu_heavy_tasks.*': {'queue': 'gpu'},
    'src.tasks.cpu_heavy_tasks.*': {'queue': 'cpu_heavy'},
    'src.tasks.cpu_light_tasks.*': {'queue': 'cpu_light'},
}

# --- ResilientTask Class ---
class ResilientTask(app.Task):
    def on_failure(self, exc, task_id, args, kwargs, einfo):
        log = structlog.get_logger()
        if self.request.retries >= self.max_retries:
            log.error("task.permanent_failure", exc_info=einfo, retries=self.request.retries)
            dead_letter_message = {
                'task': self.name, 'id': task_id, 'args': args, 'kwargs': kwargs,
                'exc': str(exc), 'traceback': einfo.traceback,
                'job_id': getattr(self.request, 'job_id', 'unknown')
            }
            with self.app.producer_pool.acquire(block=True) as producer:
                producer.publish(json.dumps(dead_letter_message), exchange=dead_letter_exchange, routing_key='dead_letter')
            log.info("task.sent_to_dlq")

# --- Logging Configuration ---
@after_setup_logger.connect
@after_setup_task_logger.connect
def setup_celery_logging(**kwargs):
    setup_logging()
    
# 🔹 3. Add the signal handler to pre-load models
@worker_process_init.connect
def on_worker_process_init(**kwargs):
    """
    This function is called by Celery when a worker process starts.
    It calls our initializer to pre-load all ML models into memory.
    """
    print("--- Celery Worker Process Starting ---")
    initialize_ml_service()

# --- Context Management Signals (remain the same) ---
@task_prerun.connect
def on_task_prerun(task_id, task, args, **kwargs):
    job_id = "unknown"
    if args and isinstance(args[0], str):
        job_id = args[0]
    task.request.job_id = job_id
    structlog.contextvars.bind_contextvars(
        task_id=task_id,
        task_name=task.name,
        job_id=job_id,
    )

@task_postrun.connect
def on_task_postrun(task_id, task, args, kwargs, retval, state, **extra):
    structlog.contextvars.clear_contextvars()