import nest_asyncio
import os
import sys

# Apply the patch before anything else is imported.
# This is the most critical step.
nest_asyncio.apply()

# This is a simple reimplementation of the 'celery' command-line utility.
# It ensures our patch is active before Celery starts.
if __name__ == "__main__":
    # Set the default Celery app
    os.environ.setdefault('CELERY_APP', 'src.worker.app')
    
    # We need to add the current directory to sys.path to allow imports like 'src.worker'
    sys.path.insert(0, os.getcwd())

    from celery.bin import celery
    
    # This mimics the 'celery -A src.worker.app worker ...' command
    celery.main()