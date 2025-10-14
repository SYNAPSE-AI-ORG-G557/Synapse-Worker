# FILE: src/worker.py

import multiprocessing

# ✨ FIX: Set the start method to 'spawn' for CUDA compatibility.
# This MUST be done at the very top, before other imports that might
# use multiprocessing, to avoid a RuntimeError.
try:
    multiprocessing.set_start_method("spawn", force=True)
    print("--- Multiprocessing start method set to 'spawn' ---")
except RuntimeError:
    # This can happen if the context is already set. We can ignore it
    # if the method is already what we want.
    if multiprocessing.get_start_method() != "spawn":
        print("!!! Could not set multiprocessing start method to 'spawn' !!!")
        pass

import json
import structlog
from celery import Celery
from kombu import Exchange, Queue
from celery.signals import (
    task_prerun,
    task_postrun,
    after_setup_logger,
    after_setup_task_logger,
    worker_process_init
)
from src.core.config import settings
from src.core.logging_config import setup_logging
# Conditional import based on worker type
import os
if os.getenv('ML_DEVICE') == 'cuda':
    from src.services.main_service import initialize_ml_service
else:
    from src.services.cpu_main_service import initialize_ml_service
from celery.schedules import crontab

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
# Determine which tasks to include based on worker type
def get_task_includes():
    base_tasks = [
        "src.tasks.agentic_tasks", 
        "src.tasks.user_tasks"
    ]
    
    if settings.WORKER_TYPE == "gpu":
        # GPU workers only include GPU tasks
        return base_tasks + ["src.tasks.gpu_heavy_tasks"]
    elif settings.WORKER_TYPE == "cpu":
        # CPU workers only include CPU tasks
        return base_tasks + ["src.tasks.cpu_light_tasks", "src.tasks.cpu_heavy_tasks"]
    else:
        # Mixed workers include all tasks (default behavior)
        return base_tasks + [
            "src.tasks.cpu_light_tasks",
            "src.tasks.cpu_heavy_tasks", 
            "src.tasks.gpu_heavy_tasks"
        ]

app = Celery(
    "synapse_worker",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=get_task_includes()
)
app.conf.update(
    task_track_started=True,
    task_queues=task_queues,
    task_default_queue='cpu_light',
    task_default_exchange='default',
    task_default_routing_key='cpu_light',
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    # Normal time limits for browser automation
        task_time_limit=None,  # No time limit (for multi-step automation with long delays)
        task_soft_time_limit=None,  # No soft time limit
    # Fix Celery 6.0+ deprecation warning
    broker_connection_retry_on_startup=True,
)
app.conf.task_routes = {
    'src.tasks.gpu_heavy_tasks.*': {'queue': 'gpu'},
    'src.tasks.cpu_heavy_tasks.*': {'queue': 'cpu_heavy'},
    'src.tasks.cpu_light_tasks.*': {'queue': 'cpu_light'},
}

# ADD THIS BLOCK to configure Celery Beat
# Using default in-memory scheduler for simplicity and reliability
# app.conf.beat_scheduler = 'sqlalchemy_celery_beat.schedulers:DatabaseScheduler'
# app.conf.beat_dburi = str(settings.DATABASE_DSN_SYNC) # Use the new sync connection string
# app.conf.beat_schema = "public"
app.conf.beat_schedule = {
    'discover-and-dispatch-daily-songs': {
        'task': 'workflows.discover_and_dispatch_daily_songs',
        'schedule': crontab(hour=8, minute=0),
    },
}
app.conf.timezone = 'UTC'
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
    
# --- Worker Initialization ---
@worker_process_init.connect
def on_worker_process_init(**kwargs):
    """
    Called when a prefork worker process starts.
    It pre-loads ML models only for GPU workers. DB connections are handled by session_manager.
    """
    print("--- [WORKER_INIT] Celery Worker Process Starting ---")
    
    # Only initialize ML services for GPU workers
    if settings.ML_DEVICE == "cuda":
        print("--- [WORKER_INIT] GPU Worker detected, initializing ML services ---")
        initialize_ml_service()
    else:
        print("--- [WORKER_INIT] CPU Worker detected, skipping ML service initialization ---")

# --- Context Management Signals ---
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