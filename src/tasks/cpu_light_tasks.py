from src.worker import app  # Import the app instance from your worker.py
import time

@app.task
def example_light_task(message: str):
    """A simple placeholder for a light CPU task."""
    time.sleep(2)  # Simulate a 2-second task
    return f"Light task processed message: {message}"