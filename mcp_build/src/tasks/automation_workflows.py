import uuid
import httpx
import structlog
from src.worker import app, ResilientTask

from sqlalchemy import select
from src.db.models import User
from src.db.session_manager import get_db_session
from src.tasks.loop import run as _run

log = structlog.get_logger(__name__)

@app.task(name="workflows.daily_summary", base=ResilientTask, queue="cpu_light")
def daily_summary_workflow(user_id: str, topic: str):
    """
    Workflow that calls the Tooling-Engine to get data, then can chain
    to other internal tasks for summarization.
    """
    log.info("Executing daily summary workflow", user_id=user_id, topic=topic)

    try:
        # Use the internal Docker service name for the tool server
        tool_server_url = "http://web_search_server:8001/execute/search_web"
        response = httpx.post(tool_server_url, json={"query": f"latest news on {topic}"})
        response.raise_for_status()
        search_results = response.json().get('results', 'No results found.')
        log.info("Tool server returned data", data=search_results)

        # Now, you can pass this data to another task if needed, e.g., summarization
        # For simplicity, we'll just log it.
        final_summary = f"Daily summary for {topic}: {search_results}"

        # In a real scenario, you would now send this summary to the user
        # via a notification task that pushes to the backend's websocket.
        log.info("Workflow complete.", user_id=user_id, summary=final_summary)

    except httpx.RequestError as e:
        log.error("Workflow failed: Could not call tool server.", error=str(e))
        # You could add retry logic here or send a failure notification
    except Exception as e:
        log.error("An unexpected error occurred in the workflow.", error=str(e))

    return {"status": "complete", "user_id": user_id}

@app.task(name="workflows.calendar_reminder", base=ResilientTask, queue="cpu_light")
def calendar_reminder_workflow(user_id: str, summary: str, time_str: str, description: str | None = None):
    log.info("Executing calendar reminder workflow", user_id=user_id, summary=summary)
    try:
        user_auth_token = create_internal_service_token(user_id)
        tool_server_url = "http://google_calendar_server:8007/execute/create_event"
        payload = {
            "user_auth_token": user_auth_token,
            "summary": summary,
            "description": description,
            "time_str": time_str
        }
        response = httpx.post(tool_server_url, json=payload, timeout=30)
        response.raise_for_status()
        log.info("Successfully created calendar event via tool server.", user_id=user_id)
    except Exception as e:
        log.error("Calendar reminder workflow failed.", error=str(e), user_id=user_id)

@app.task(name="workflows.daily_song_email", base=ResilientTask, queue="cpu_light")
def daily_song_email_workflow(user_id: str, user_email: str, song_link: str, song_name: str):
    log.info("Executing daily song email workflow", user_id=user_id)
    try:
        user_auth_token = create_internal_service_token(user_id)
        tool_server_url = "http://gmail_server:8008/execute/send_email"
        payload = {
            "user_auth_token": user_auth_token,
            "to": user_email,
            "subject": "🎵 Your Daily Song is Here!",
            "body": f"Good morning! ☀️\n\nHere is your song for the day: {song_name}\n\nListen here: {song_link}\n\nHave a great day!"
        }
        response = httpx.post(tool_server_url, json=payload, timeout=30)
        response.raise_for_status()
        log.info("Successfully sent daily song email via tool server.", user_id=user_id)
    except Exception as e:
        log.error("Daily song email workflow failed.", error=str(e), user_id=user_id)

@app.task(name="workflows.daily_song_orchestrator", base=ResilientTask, queue="cpu_light")
def daily_song_orchestrator_workflow(user_id: str, user_email: str, topic: str = "trending song on YouTube Music"):
    """
    Orchestrator workflow that finds a song and then triggers the email workflow.
    This is the task that Celery Beat will schedule.
    """
    log.info("Executing daily song orchestrator", user_id=user_id, topic=topic)
    try:
        # Step 1: Call the Web Search tool to find a song
        tool_server_url = "http://web_search_server:8001/execute/search_web"
        search_response = httpx.post(tool_server_url, json={"query": f"what is a {topic}"})
        search_response.raise_for_status()
        
        # A simple way to parse the result - you can make this more robust
        search_results = search_response.json().get('results', ['No results found.'])
        first_result = search_results[0] if search_results else "No song found"
        
        # Assume the first result is a string like "Song Name - Artist - YouTube Link"
        parts = first_result.split('-')
        song_name = parts[0].strip()
        song_link = parts[-1].strip() if 'http' in parts[-1] else "https://www.youtube.com"

        log.info("Found daily song", song_name=song_name, song_link=song_link)

        # Step 2: Chain to the email task with the song details
        daily_song_email_workflow.delay(
            user_id=user_id,
            user_email=user_email,
            song_link=song_link,
            song_name=song_name
        )
        
    except httpx.RequestError as e:
        log.error("Orchestrator failed: Could not call tool server.", error=str(e))
    except Exception as e:
        log.error("An unexpected error occurred in the orchestrator workflow.", error=str(e))

    return {"status": "orchestrator complete", "user_id": user_id}

@app.task(name="workflows.discover_and_dispatch_daily_songs", base=ResilientTask, queue="cpu_light")
def discover_and_dispatch_daily_songs():
    """
    Runs on a schedule, finds all subscribed users, and dispatches
    the daily song orchestrator task for each one.
    """
    log.info("Dispatcher running: Discovering users subscribed to daily song.")

    async def _find_and_dispatch():
        async with get_db_session() as session:
            stmt = select(User).where(User.daily_song_subscribed == True)
            result = await session.execute(stmt)
            subscribed_users = result.scalars().all()

            if not subscribed_users:
                log.info("No users are subscribed to the daily song service.")
                return

            log.info(f"Found {len(subscribed_users)} subscribed users. Dispatching tasks.")
            for user in subscribed_users:
                log.info("Dispatching daily song for user", user_id=str(user.uuid))
                daily_song_orchestrator_workflow.delay(
                    user_id=str(user.uuid),
                    user_email=user.email,
                    topic="song of the day"
                )
    _run(_find_and_dispatch())