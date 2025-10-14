"""
Jarvis Automation Scheduler - Integrates beat scheduler functionality into Jarvis automation server.
This allows the Jarvis server to handle scheduled automations directly.
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.jobstores.memory import MemoryJobStore
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.triggers.date import DateTrigger
import uuid

log = logging.getLogger(__name__)

class JarvisScheduler:
    """
    Scheduler for Jarvis automation tasks.
    Integrates with the Jarvis automation server to handle scheduled automations.
    """
    
    def __init__(self):
        self.scheduler = AsyncIOScheduler(
            jobstores={'default': MemoryJobStore()},
            timezone='UTC'
        )
        self.jarvis_server_url = "http://localhost:8012"  # Internal communication
        self.scheduled_jobs: Dict[str, Dict[str, Any]] = {}
        
    async def start(self):
        """Start the scheduler"""
        try:
            self.scheduler.start()
            log.info("✅ Jarvis scheduler started successfully")
            
            # Add some default scheduled automations
            await self._setup_default_schedules()
            
        except Exception as e:
            log.error(f"❌ Failed to start Jarvis scheduler: {e}")
            raise
    
    async def stop(self):
        """Stop the scheduler"""
        try:
            self.scheduler.shutdown()
            log.info("✅ Jarvis scheduler stopped successfully")
        except Exception as e:
            log.error(f"❌ Failed to stop Jarvis scheduler: {e}")
    
    async def _setup_default_schedules(self):
        """Setup default scheduled automations"""
        try:
            # Daily weather check at 9 AM
            await self.add_scheduled_automation(
                name="daily-weather-check",
                schedule="0 9 * * *",  # Daily at 9 AM
                automation_request="check weather in hyderabad today",
                user_id="system"
            )
            
            # Weekly reminder on Sunday at 2 PM
            await self.add_scheduled_automation(
                name="weekly-reminder",
                schedule="0 14 * * 0",  # Sunday at 2 PM
                automation_request="remind me to call mom this week",
                user_id="system"
            )
            
            log.info("✅ Default scheduled automations setup complete")
            
        except Exception as e:
            log.error(f"❌ Failed to setup default schedules: {e}")
    
    async def add_scheduled_automation(
        self,
        name: str,
        schedule: str,
        automation_request: str,
        user_id: str = "system",
        **kwargs
    ) -> str:
        """
        Add a scheduled automation to the scheduler.
        
        Args:
            name: Unique name for the scheduled task
            schedule: Cron expression or interval (e.g., "0 9 * * *" or "30m")
            automation_request: The automation request to execute
            user_id: User ID (defaults to "system")
            **kwargs: Additional parameters
            
        Returns:
            Job ID
        """
        try:
            job_id = str(uuid.uuid4())
            
            # Parse schedule
            trigger = self._parse_schedule(schedule)
            
            # Add job to scheduler
            job = self.scheduler.add_job(
                func=self._execute_scheduled_automation,
                trigger=trigger,
                args=[automation_request, user_id, name],
                id=job_id,
                name=name,
                replace_existing=True
            )
            
            # Store job metadata
            self.scheduled_jobs[job_id] = {
                "name": name,
                "schedule": schedule,
                "automation_request": automation_request,
                "user_id": user_id,
                "job": job,
                "created_at": datetime.utcnow(),
                **kwargs
            }
            
            log.info(f"✅ Added scheduled automation: {name} (ID: {job_id})")
            return job_id
            
        except Exception as e:
            log.error(f"❌ Failed to add scheduled automation {name}: {e}")
            raise
    
    def _parse_schedule(self, schedule: str):
        """Parse schedule string into APScheduler trigger"""
        try:
            # Handle natural language schedules first
            schedule_lower = schedule.lower().strip()
            
            # Handle "in X minutes/hours/days" format
            if schedule_lower.startswith('in '):
                import re
                # Extract number and unit
                match = re.search(r'in (\d+)\s*(minute|minutes|min|mins|hour|hours|hr|hrs|day|days|d|second|seconds|sec|secs)s?', schedule_lower)
                if match:
                    number = int(match.group(1))
                    unit = match.group(2).lower()
                    
                    if unit in ['minute', 'minutes', 'min', 'mins']:
                        return IntervalTrigger(minutes=number)
                    elif unit in ['hour', 'hours', 'hr', 'hrs']:
                        return IntervalTrigger(hours=number)
                    elif unit in ['day', 'days', 'd']:
                        return IntervalTrigger(days=number)
                    elif unit in ['second', 'seconds', 'sec', 'secs']:
                        return IntervalTrigger(seconds=number)
            
            # Handle cron expressions
            if " " in schedule and len(schedule.split()) >= 5:
                parts = schedule.split()
                if len(parts) == 5:
                    # Standard cron: minute hour day month day_of_week
                    minute, hour, day, month, day_of_week = parts
                    return CronTrigger(
                        minute=minute,
                        hour=hour,
                        day=day,
                        month=month,
                        day_of_week=day_of_week
                    )
                elif len(parts) == 6:
                    # Extended cron: second minute hour day month day_of_week
                    second, minute, hour, day, month, day_of_week = parts
                    return CronTrigger(
                        second=second,
                        minute=minute,
                        hour=hour,
                        day=day,
                        month=month,
                        day_of_week=day_of_week
                    )
            
            # Handle interval expressions
            if schedule.endswith('s'):
                seconds = int(schedule[:-1])
                return IntervalTrigger(seconds=seconds)
            elif schedule.endswith('m'):
                minutes = int(schedule[:-1])
                return IntervalTrigger(minutes=minutes)
            elif schedule.endswith('h'):
                hours = int(schedule[:-1])
                return IntervalTrigger(hours=hours)
            elif schedule.endswith('d'):
                days = int(schedule[:-1])
                return IntervalTrigger(days=days)
            
            # Default to daily at 9 AM if parsing fails
            log.warning(f"Could not parse schedule '{schedule}', defaulting to daily at 9 AM")
            return CronTrigger(hour=9, minute=0)
            
        except Exception as e:
            log.error(f"❌ Failed to parse schedule '{schedule}': {e}")
            return CronTrigger(hour=9, minute=0)  # Default fallback
    
    async def _execute_scheduled_automation(
        self,
        automation_request: str,
        user_id: str,
        schedule_name: str
    ):
        """Execute a scheduled automation"""
        try:
            log.info(f"🕐 Executing scheduled automation: {schedule_name}")
            log.info(f"📝 Request: {automation_request}")
            log.info(f"👤 User: {user_id}")
            
            # Create a job ID for this scheduled execution
            execution_id = str(uuid.uuid4())
            conversation_id = f"scheduled_{execution_id[:8]}"
            
            # Call the Jarvis automation server
            import httpx
            async with httpx.AsyncClient() as client:
                payload = {
                    "user_request": automation_request,
                    "user_id": user_id,
                    "conversation_id": conversation_id,
                    "job_id": execution_id,
                    "schedule_name": schedule_name
                }
                
                response = await client.post(
                    f"{self.jarvis_server_url}/execute/jarvis_automation",
                    json=payload,
                    timeout=60
                )
                response.raise_for_status()
                result = await response.json()
                
                log.info(f"✅ Scheduled automation completed: {schedule_name}")
                log.info(f"📊 Result: {result.get('status', 'unknown')}")
                
                return result
                
        except Exception as e:
            log.error(f"❌ Failed to execute scheduled automation {schedule_name}: {e}")
            raise
    
    async def remove_scheduled_automation(self, job_id: str) -> bool:
        """Remove a scheduled automation"""
        try:
            if job_id in self.scheduled_jobs:
                self.scheduler.remove_job(job_id)
                del self.scheduled_jobs[job_id]
                log.info(f"✅ Removed scheduled automation: {job_id}")
                return True
            else:
                log.warning(f"⚠️ Scheduled automation not found: {job_id}")
                return False
                
        except Exception as e:
            log.error(f"❌ Failed to remove scheduled automation {job_id}: {e}")
            return False
    
    async def list_scheduled_automations(self) -> List[Dict[str, Any]]:
        """List all scheduled automations"""
        try:
            jobs = []
            for job_id, job_info in self.scheduled_jobs.items():
                job = job_info["job"]
                jobs.append({
                    "job_id": job_id,
                    "name": job_info["name"],
                    "schedule": job_info["schedule"],
                    "automation_request": job_info["automation_request"],
                    "user_id": job_info["user_id"],
                    "next_run": job.next_run_time.isoformat() if job.next_run_time else None,
                    "created_at": job_info["created_at"].isoformat()
                })
            
            return jobs
            
        except Exception as e:
            log.error(f"❌ Failed to list scheduled automations: {e}")
            return []
    
    async def get_scheduled_automation(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Get details of a specific scheduled automation"""
        try:
            if job_id in self.scheduled_jobs:
                job_info = self.scheduled_jobs[job_id]
                job = job_info["job"]
                return {
                    "job_id": job_id,
                    "name": job_info["name"],
                    "schedule": job_info["schedule"],
                    "automation_request": job_info["automation_request"],
                    "user_id": job_info["user_id"],
                    "next_run": job.next_run_time.isoformat() if job.next_run_time else None,
                    "created_at": job_info["created_at"].isoformat()
                }
            else:
                return None
                
        except Exception as e:
            log.error(f"❌ Failed to get scheduled automation {job_id}: {e}")
            return None

# Global scheduler instance
jarvis_scheduler = JarvisScheduler()

# Common schedule patterns for easy use
SCHEDULE_PATTERNS = {
    "daily_9am": "0 9 * * *",
    "daily_6pm": "0 18 * * *",
    "weekly_sunday_2pm": "0 14 * * 0",
    "hourly": "0 * * * *",
    "every_30min": "30m",
    "every_15min": "15m",
    "every_5min": "5m",
    "weekdays_9am": "0 9 * * 1-5",
    "weekends_10am": "0 10 * * 6,0",
    "every_hour": "1h",
    "every_2hours": "2h",
    "every_6hours": "6h",
    "every_12hours": "12h",
    "every_day": "1d",
    "every_week": "7d"
}
