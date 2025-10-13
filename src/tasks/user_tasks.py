import uuid
from sqlalchemy import update

from src.worker import app, ResilientTask
from src.db.session_manager import get_db_session
from src.db.models import User
from src.tasks.loop import run as _run
import structlog

log = structlog.get_logger(__name__)

async def async_update_subscription_task(user_id: str, service: str, action: str):
    """
    Updates the user's subscription status in the database.
    """
    log.info("Updating user subscription", user_id=user_id, service=service, action=action)

    # Only allowed service
    if service != 'daily_song':
        log.warn("Attempted to update subscription for unknown service", service=service)
        return

    is_subscribed = (action == "subscribe")
    user_uuid = uuid.UUID(user_id)

    async with get_db_session() as session:
        try:
            stmt = (
                update(User)
                .where(User.uuid == user_uuid)
                .values(daily_song_subscribed=is_subscribed)
            )
            result = await session.execute(stmt)
            await session.commit()

            if result.rowcount == 0:
                log.error("User not found for subscription update", user_id=user_id)
            else:
                log.info("Successfully updated user subscription status", user_id=user_id, subscribed=is_subscribed)
        except Exception as e:
            await session.rollback()
            log.error("Database error during subscription update", error=str(e))

@app.task(name="tasks.user.update_subscription", base=ResilientTask, queue="cpu_light")
def update_subscription_task(user_id: str, service: str, action: str) -> None:
    _run(async_update_subscription_task(user_id, service, action))
