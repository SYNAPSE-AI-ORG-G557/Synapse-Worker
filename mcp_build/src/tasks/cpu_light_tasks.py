# src/tasks/cpu_light_tasks.py
from __future__ import annotations

import uuid
import re
import httpx
from typing import Optional, List

from src.worker import app, ResilientTask
from src.schemas.job import JobCreate, JobStateEnum
from src.schemas.websocket import WSClarificationRequest
from src.db.session_manager import get_db_session
from src.core.redis_client import get_redis_context
from src.services.real.db_service import RealDatabaseService
from src.services.real.redis_service import RealRedisService
# Removed ml_service_context import - CPU workers should not use heavy ML services
from src.worker import app as celery_app
from src.tasks.loop import run as _run  # ✅ persistent loop runner
import structlog

# Note: We don't import GPU tasks directly to avoid circular imports
# Instead, we use the task name string with proper routing

log = structlog.get_logger(__name__)


# ==============================================================================
#  Utility Functions
# ==============================================================================

def create_internal_service_token(user_id: str) -> str:
    """Create a simple internal service token for authentication."""
    # Simple token format: "internal_{user_id}_{timestamp}"
    import time
    timestamp = int(time.time())
    return f"internal_{user_id}_{timestamp}"


# ==============================================================================
#  Async Core Logic Functions
# ==============================================================================
async def async_route_input_task(
    job_id: str,
    user_id: str,
    job_in_dict: dict,
    conversation_id: str,
    is_personalization_enabled: bool,  # This is no longer needed but kept for signature consistency
) -> None:
    """
    This task is now a simple dispatcher. It receives the user's input
    and immediately forwards it to the new LLM-powered router task.
    """
    job_uuid = uuid.UUID(job_id)
    job_in = JobCreate.model_validate(job_in_dict)

    # Update job status to PROCESSING as before
    async with get_redis_context() as redis_client, get_db_session() as session:
        db_service = RealDatabaseService(session)
        redis_service = RealRedisService(redis_client)
        await db_service.update_job_status(job_uuid, JobStateEnum.PROCESSING)
        await redis_service.publish_job_update(
            job_uuid, {"status": JobStateEnum.PROCESSING.value, "user_id": user_id}
        )

    # --- CORE CHANGE ---
    # Always send the query to the new LLM router for a decision.
    log.info("Forwarding user query to the LLM router.", job_id=job_id)
    celery_app.send_task(
        "llm_router_task",
        kwargs={
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "user_query": job_in.input_data,
        },
    )


async def async_web_search_task(
    job_id: str, user_id: str, conversation_id: str, search_query: str, original_text: str
) -> None:
    """
    Execute web search using the Tooling Engine and synthesize the results.
    """
    log.info("Executing web search task", job_id=job_id, search_query=search_query[:100])
    
    try:
        # Call the web search server from Tooling Engine
        tool_server_url = "http://web_search_server:8001/execute/search_web"
        response = httpx.post(tool_server_url, json={"query": search_query}, timeout=30)
        response.raise_for_status()
        search_results = response.json().get('results', 'No results found.')
        
        log.info("Web search completed", job_id=job_id, results_count=len(search_results) if isinstance(search_results, list) else 1)
        
        # Format the search results for synthesis
        if isinstance(search_results, list):
            formatted_results = "\n".join([f"- {result}" for result in search_results[:5]])  # Limit to top 5 results
        else:
            formatted_results = str(search_results)
        
        # Add search results to conversation history
        async with get_db_session() as session:
            db_service = RealDatabaseService(session)
            await db_service.add_chat_message(
                user_id=uuid.UUID(user_id),
                conversation_id=uuid.UUID(conversation_id),
                role="assistant",
                content=f"Web search results for '{search_query}':\n{formatted_results}",
                job_id=uuid.UUID(job_id),
            )
        
        # Now synthesize a response using the search results
        celery_app.send_task(
            "synthesize_info_task",
            kwargs={
                "job_id": job_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "user_query": original_text,
                "detected_intents": ["web_search"],
                "context": [formatted_results],
                "was_info_stored": False,
                "is_clarification_request": False,
                "conflicting_data": None,
            },
            queue="gpu"
        )
        
    except httpx.RequestError as e:
        log.error("Web search failed: Could not call tool server", error=str(e), job_id=job_id)
        # Fallback to direct response
        await async_finalize_job_task(
            job_id,
            user_id,
            conversation_id,
            f"I'm sorry, I couldn't perform the web search at the moment. Error: {str(e)}"
        )
    except Exception as e:
        log.error("Unexpected error in web search task", error=str(e), job_id=job_id)
        await async_finalize_job_task(
            job_id,
            user_id,
            conversation_id,
            f"I encountered an error while searching the web: {str(e)}"
        )


async def async_reminder_task(
    job_id: str, user_id: str, conversation_id: str, reminder_request: str, original_text: str
) -> None:
    """
    Execute reminder setting using the Tooling Engine.
    """
    log.info("Executing reminder task", job_id=job_id, reminder_request=reminder_request[:100])
    
    try:
        # Parse the reminder request to extract time and message
        # Enhanced parser that handles seconds, minutes, hours, days, weeks
        time_match = re.search(r'\b(?:in|after)\s+(\d+)\s+(second|sec|minute|min|hour|hr|day|week)s?\b', reminder_request, re.I)
        if not time_match:
            time_match = re.search(r'\b(at|on)\s+(\d+:\d+)\b', reminder_request, re.I)
            if time_match:
                time_str = time_match.group(2)
            else:
                time_str = "in 1 minute"  # Default fallback
        else:
            amount = time_match.group(1)
            unit = time_match.group(2)
            # Normalize unit names for dateparser
            if unit in ['sec', 'second']:
                unit = 'second'
            elif unit in ['min', 'minute']:
                unit = 'minute'
            elif unit in ['hr', 'hour']:
                unit = 'hour'
            time_str = f"in {amount} {unit}s"
        
        # Extract the message (everything after "remind me to" or similar)
        message_match = re.search(r'\bremind\s+me\s+to\s+(.+?)(?:\s+in|\s+at|\s+after|$)', reminder_request, re.I)
        if message_match:
            message = message_match.group(1).strip()
        else:
            message = reminder_request.replace("remind me", "").strip()
        
        # Call the reminder server
        tool_server_url = "http://reminder_server:8003/execute/set_reminder"
        payload = {
            "time_str": time_str,
            "message": message,
            "user_id": user_id,
            "conversation_id": conversation_id
        }
        response = httpx.post(tool_server_url, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        
        log.info("Reminder set successfully", job_id=job_id, result=result)
        
        # Finalize with success message
        success_message = f"⏰ Reminder set for {time_str}: {message}"
        await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
        
    except Exception as e:
        log.error("Reminder task failed", error=str(e), job_id=job_id)
        await async_finalize_job_task(
            job_id, user_id, conversation_id,
            f"I couldn't set the reminder: {str(e)}"
        )


async def async_calendar_task(
    job_id: str, user_id: str, conversation_id: str, calendar_request: str, original_text: str
) -> None:
    """
    Execute calendar event creation using the Tooling Engine.
    """
    log.info("Executing calendar task", job_id=job_id, calendar_request=calendar_request[:100])
    
    try:
        # Parse the calendar request
        # Extract event title
        title_match = re.search(r'\b(?:called|named|titled)\s+[\'"]([^\'"]+)[\'"]', calendar_request, re.I)
        if not title_match:
            title_match = re.search(r'\b(?:event|meeting|appointment)\s+(?:for|called|named)\s+([^.]+)', calendar_request, re.I)
        
        if title_match:
            summary = title_match.group(1).strip()
        else:
            summary = "Scheduled Event"
        
        # Extract time
        time_match = re.search(r'\b(?:tomorrow|today|next\s+week)\s+(?:at|@)\s+(\d+:\d+)', calendar_request, re.I)
        if time_match:
            time_str = f"{time_match.group(0)}"
        else:
            time_match = re.search(r'\b(at|@)\s+(\d+:\d+)', calendar_request, re.I)
            if time_match:
                time_str = f"today at {time_match.group(2)}"
            else:
                time_str = "tomorrow at 3 PM"  # Default fallback
        
        # Create auth token
        user_auth_token = create_internal_service_token(user_id)
        
        # Call the calendar server
        tool_server_url = "http://google_calendar_server:8007/execute/create_event"
        payload = {
            "user_auth_token": user_auth_token,
            "summary": summary,
            "description": f"Created from: {calendar_request}",
            "time_str": time_str
        }
        response = httpx.post(tool_server_url, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        
        log.info("Calendar event created successfully", job_id=job_id, result=result)
        
        # Finalize with success message
        success_message = f"✅ Calendar event '{summary}' scheduled for {time_str}."
        await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
        
    except Exception as e:
        log.error("Calendar task failed", error=str(e), job_id=job_id)
        await async_finalize_job_task(
            job_id, user_id, conversation_id,
            f"I couldn't create the calendar event: {str(e)}"
        )


async def async_file_operation_task(
    job_id: str, user_id: str, conversation_id: str, file_operation: str, original_text: str
) -> None:
    """
    Execute file operations using the Tooling Engine.
    """
    log.info("Executing file operation task", job_id=job_id, file_operation=file_operation[:100])
    
    try:
        # Debug logging
        log.info(f"File operation analysis: '{file_operation}'", job_id=job_id)
        
        # Determine if it's a read or write operation - improved natural language parsing
        write_patterns = [
            r'\b(?:write|create|make)\s+(?:a\s+)?(?:file\s+)?(?:named|called)?\s*([^\s]+\.(?:txt|md|json|csv|py|js|html|css))\s+(?:with\s+)?(?:content\s+)?(?:is\s+)?[\'"]([^\'"]+)[\'"]',
            r'\b(?:write|create|make)\s+(?:a\s+)?(?:file\s+)?(?:named|called)?\s*([^\s]+\.(?:txt|md|json|csv|py|js|html|css))\s+(?:with\s+)?(?:content\s+)?(?:is\s+)?([^\'"\n]+?)(?:\s+inside\s+it|\s+in\s+it|$)',
            r'\b(?:write|create|make)\s+(?:a\s+)?([^\s]+\.(?:txt|md|json|csv|py|js|html|css))\s+(?:and\s+)?(?:content\s+)?(?:is\s+)?[\'"]([^\'"]+)[\'"]',
            r'\b(?:write|create|make)\s+(?:a\s+)?([^\s]+\.(?:txt|md|json|csv|py|js|html|css))\s+(?:and\s+)?(?:content\s+)?(?:is\s+)?([^\'"\n]+?)(?:\s+inside\s+it|\s+in\s+it|$)',
        ]
        
        filename = None
        content = None
        
        for pattern in write_patterns:
            match = re.search(pattern, file_operation, re.I)
            if match:
                filename = match.group(1)
                content = match.group(2)
                log.info(f"Write operation detected - filename: {filename}, content: {content}", job_id=job_id)
                break
        
        if filename and content:
            # Clean up the content
            content = content.strip()
            if content.startswith('"') and content.endswith('"'):
                content = content[1:-1]
            if content.startswith("'") and content.endswith("'"):
                content = content[1:-1]
            
            tool_server_url = "http://file_access_server:8002/execute/write_file"
            payload = {
                "path": filename,
                "content": content
            }
            response = httpx.post(tool_server_url, json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()
            
            success_message = f"📝 Created {filename} with: {content}"
            await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
        elif re.search(r'\b(?:write|create|make)\s+(?:a\s+)?(?:file|note)', file_operation, re.I):
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                "I need both a filename (with extension like .txt) and content to create a file. Please specify both clearly."
            )
        
        elif re.search(r'\bread\b', file_operation, re.I):
            # Read operation - improved filename detection
            log.info("Detected read operation", job_id=job_id)
            
            # Multiple patterns to find filename
            filename_patterns = [
                r'\b([a-zA-Z0-9_-]+\.(?:txt|md|json|csv|py|js|html|css))\b',  # Direct filename with extension
                r'\bread\s+([a-zA-Z0-9_-]+\.(?:txt|md|json|csv|py|js|html|css))\b',  # "read filename.txt"
                r'\bread\s+(?:the\s+)?(?:file\s+)?(?:named|called)?\s*([a-zA-Z0-9_-]+\.(?:txt|md|json|csv|py|js|html|css))\b',  # "read the file named filename.txt"
                r'\b(?:file\s+)?(?:named|called)\s+([a-zA-Z0-9_-]+\.(?:txt|md|json|csv|py|js|html|css))\b',  # "file named filename.txt"
            ]
            
            filename = None
            for pattern in filename_patterns:
                match = re.search(pattern, file_operation, re.I)
                if match:
                    filename = match.group(1)
                    log.info(f"Found filename: {filename}", job_id=job_id)
                    break
            
            if filename:
                tool_server_url = "http://file_access_server:8002/execute/read_file"
                payload = {"path": filename}
                log.info(f"Calling file access server: {tool_server_url}", job_id=job_id)
                response = httpx.post(tool_server_url, json=payload, timeout=30)
                response.raise_for_status()
                result = response.json()
                log.info(f"File access server response: {result}", job_id=job_id)
                
                if "content" in result:
                    content = result['content']
                    success_message = f"📄 **{filename}**:\n```\n{content}\n```"
                else:
                    success_message = f"❌ Error reading file: {result.get('error', 'Unknown error')}"
                
                await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
            else:
                await async_finalize_job_task(
                    job_id, user_id, conversation_id,
                    "Please specify which file you want me to read (e.g., 'read notes.txt')."
                )
        else:
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                "I can help you read or write files. Please specify what you'd like to do."
            )
        
    except Exception as e:
        log.error("File operation task failed", error=str(e), job_id=job_id)
        await async_finalize_job_task(
            job_id, user_id, conversation_id,
            f"I couldn't complete the file operation: {str(e)}"
        )


async def async_shell_command_task(
    job_id: str, user_id: str, conversation_id: str, shell_command: str, original_text: str
) -> None:
    """
    Execute shell commands using the Tooling Engine.
    """
    log.info("Executing shell command task", job_id=job_id, shell_command=shell_command[:100])
    
    try:
        # Parse the command request - prioritize showing Your Space files
        if re.search(r'\b(?:list|show)\s+(?:all\s+)?(?:files|directories)\b', shell_command, re.I) or \
           re.search(r'\blist\s+all\s+the\s+files\b', shell_command, re.I) or \
           re.search(r'\bfiles\s+in\s+(?:the\s+)?(?:current\s+)?directory\b', shell_command, re.I):
            # Show files from Your Space instead of container directory
            tool_server_url = "http://file_access_server:8002/list_files"
            response = httpx.get(tool_server_url, timeout=30)
            response.raise_for_status()
            result = response.json()
            
            if "files" in result and result["files"]:
                files_list = []
                for file_info in result["files"]:
                    files_list.append(f"📄 {file_info['name']} ({file_info['size']} bytes)")
                success_message = f"📁 Files in Your Space:\n" + "\n".join(files_list)
            else:
                success_message = "📁 Your Space is empty - no files found."
                
        elif re.search(r'\b(?:current\s+)?directory\b', shell_command, re.I) and not re.search(r'\b(?:list|show|files)\b', shell_command, re.I):
            success_message = "📁 Current directory: Your Space (sandboxed file area)"
            
        elif re.search(r'\bwho\s+am\s+i\b', shell_command, re.I):
            success_message = f"👤 You are: {user_id} (Synapse AI User)"
            
        else:
            # For other commands, try to extract and execute them
            command_match = re.search(r'\b(ls|pwd|whoami|echo)\b', shell_command, re.I)
            if command_match:
                command = command_match.group(1)
                if command == "ls":
                    # Show Your Space files for ls command
                    tool_server_url = "http://file_access_server:8002/list_files"
                    response = httpx.get(tool_server_url, timeout=30)
                    response.raise_for_status()
                    result = response.json()
                    
                    if "files" in result and result["files"]:
                        files_list = [file_info['name'] for file_info in result["files"]]
                        success_message = f"📁 Your Space files:\n" + "\n".join(files_list)
                    else:
                        success_message = "📁 Your Space is empty."
                elif command == "pwd":
                    success_message = "📁 /app/safe_files (Your Space)"
                elif command == "whoami":
                    success_message = f"👤 {user_id}"
                else:
                    # For echo and other commands, use shell server
                    tool_server_url = "http://shell_server:8004/execute/run_shell"
                    payload = {"command": command}
                    response = httpx.post(tool_server_url, json=payload, timeout=30)
                    response.raise_for_status()
                    result = response.json()
                    
                    if "stdout" in result:
                        success_message = f"🖥️ Command '{command}' output:\n{result['stdout']}"
                    else:
                        success_message = f"❌ Command failed: {result.get('error', 'Unknown error')}"
            else:
                # Default to showing Your Space files
                tool_server_url = "http://file_access_server:8002/list_files"
                response = httpx.get(tool_server_url, timeout=30)
                response.raise_for_status()
                result = response.json()
                
                if "files" in result and result["files"]:
                    files_list = [file_info['name'] for file_info in result["files"]]
                    success_message = f"📁 Your Space files:\n" + "\n".join(files_list)
                else:
                    success_message = "📁 Your Space is empty."
        
        await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
        
    except Exception as e:
        log.error("Shell command task failed", error=str(e), job_id=job_id)
        await async_finalize_job_task(
            job_id, user_id, conversation_id,
            f"I couldn't execute the shell command: {str(e)}"
        )


async def async_automation_task(
    job_id: str, user_id: str, conversation_id: str, automation_request: str, original_text: str
) -> None:
    """
    Execute automation subscription operations using the Tooling Engine.
    """
    log.info("Executing automation task", job_id=job_id, automation_request=automation_request[:100])
    
    try:
        # Determine if it's subscribe or unsubscribe
        if re.search(r'\b(?:sign\s+me\s+up|subscribe)\s+(?:for|to)\b', automation_request, re.I):
            action = "subscribe"
        elif re.search(r'\b(?:unsubscribe|opt\s+out)\s+(?:from|of)\b', automation_request, re.I):
            action = "unsubscribe"
        else:
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                "Please specify whether you want to subscribe or unsubscribe from a service."
            )
            return
        
        # Determine the service
        if re.search(r'\b(?:daily\s+)?song\s+(?:email|service)\b', automation_request, re.I):
            service = "daily_song"
        else:
            service = "daily_song"  # Default service
        
        # Call the automation server
        tool_server_url = "http://automation_server:8009/execute/update_subscription"
        payload = {
            "user_id": user_id,
            "service": service,
            "action": action
        }
        response = httpx.post(tool_server_url, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        
        success_message = result.get("message", f"✅ {action.capitalize()}d from {service} service.")
        await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
        
    except Exception as e:
        log.error("Automation task failed", error=str(e), job_id=job_id)
        await async_finalize_job_task(
            job_id, user_id, conversation_id,
            f"I couldn't complete the automation request: {str(e)}"
        )


async def async_gmail_task(
    job_id: str, user_id: str, conversation_id: str, email_request: str, original_text: str
) -> None:
    """
    Execute email sending using the Tooling Engine.
    """
    log.info("Executing gmail task", job_id=job_id, email_request=email_request[:100])
    
    try:
        # Parse email request
        to_match = re.search(r'\b(?:to|email)\s+([^\s]+@[^\s]+)', email_request, re.I)
        subject_match = re.search(r'\b(?:subject|about)\s+[\'"]([^\'"]+)[\'"]', email_request, re.I)
        body_match = re.search(r'\b(?:body|content|message)\s+[\'"]([^\'"]+)[\'"]', email_request, re.I)
        
        if not to_match:
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                "Please specify an email address to send to."
            )
            return
        
        to_email = to_match.group(1)
        subject = subject_match.group(1) if subject_match else "Message from Synapse"
        body = body_match.group(1) if body_match else "Hello! This is a message sent via Synapse."
        
        # Create auth token
        user_auth_token = create_internal_service_token(user_id)
        
        # Call the gmail server
        tool_server_url = "http://gmail_server:8008/execute/send_email"
        payload = {
            "user_auth_token": user_auth_token,
            "to": to_email,
            "subject": subject,
            "body": body
        }
        response = httpx.post(tool_server_url, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        
        success_message = f"✅ Email sent successfully to {to_email} with subject: {subject}"
        await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
        
    except Exception as e:
        log.error("Gmail task failed", error=str(e), job_id=job_id)
        await async_finalize_job_task(
            job_id, user_id, conversation_id,
            f"I couldn't send the email: {str(e)}"
        )


async def async_weather_task(
    job_id: str, user_id: str, conversation_id: str, weather_request: str, original_text: str
) -> None:
    """
    Execute weather query using MCP Gateway with fallback to custom implementation.
    """
    log.info("Executing weather task", job_id=job_id, weather_request=weather_request[:100])
    
    try:
        # Try MCP Gateway first
        from src.mcp_gateway.adapter import mcp_adapter
        
        # Extract location from the weather request using regex patterns
        location = None
        
        # Try to extract location using various patterns
        patterns = [
            # Pattern 1: "weather in Mumbai today" -> "Mumbai"
            r'\b(?:weather|temperature|forecast)\s+(?:in|at|for)\s+([A-Za-z\s]+?)(?:\s+(?:today|tomorrow|yesterday|now|tonight|this\s+(?:morning|afternoon|evening|week|month|year)))?(?:\?|$|\.)',
            # Pattern 2: "in Mumbai today" -> "Mumbai"
            r'\b(?:in|at|for)\s+([A-Za-z\s]+?)(?:\s+(?:today|tomorrow|yesterday|now|tonight|this\s+(?:morning|afternoon|evening|week|month|year)))?(?:\?|$|\.)',
            # Pattern 3: "what is the weather in Mumbai today" -> "Mumbai"
            r'\bwhat\s+(?:is|s)\s+(?:the\s+)?(?:weather|temperature)\s+(?:in|at|for)\s+([A-Za-z\s]+?)(?:\s+(?:today|tomorrow|yesterday|now|tonight|this\s+(?:morning|afternoon|evening|week|month|year)))?(?:\?|$|\.)',
            # Pattern 4: "how is the weather in Mumbai today" -> "Mumbai"
            r'\bhow\s+(?:is|s)\s+(?:the\s+)?(?:weather|temperature)\s+(?:in|at|for)\s+([A-Za-z\s]+?)(?:\s+(?:today|tomorrow|yesterday|now|tonight|this\s+(?:morning|afternoon|evening|week|month|year)))?(?:\?|$|\.)',
            # Pattern 5: "Temperature in Mumbai today" -> "Mumbai"
            r'\b(?:temperature|temp)\s+(?:in|at|for)\s+([A-Za-z\s]+?)(?:\s+(?:today|tomorrow|yesterday|now|tonight|this\s+(?:morning|afternoon|evening|week|month|year)))?(?:\?|$|\.)',
            # Pattern 6: Just city name with temporal word
            r'\b([A-Za-z\s]+?)\s+(?:today|tomorrow|yesterday|now|tonight|this\s+(?:morning|afternoon|evening|week|month|year))(?:\?|$|\.)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, weather_request, re.I)
            if match:
                location = match.group(1).strip()
                break
        
        # If no location found, try from original text
        if not location:
            for pattern in patterns:
                match = re.search(pattern, original_text, re.I)
                if match:
                    location = match.group(1).strip()
                    break
        
        # Clean up the location
        if location:
            # Remove common words that might be included
            cleanup_words = ["the", "weather", "temperature", "forecast", "conditions", 
                           "today", "tomorrow", "yesterday", "now", "tonight", 
                           "this", "morning", "afternoon", "evening", "week", "month", "year"]
            for word in cleanup_words:
                location = re.sub(r'\b' + word + r'\b', '', location, flags=re.I).strip()
            
            # Clean up extra spaces and punctuation
            location = re.sub(r'[^\w\s]', '', location).strip()
            location = re.sub(r'\s+', ' ', location).strip()
        
        # If still no location, use default
        if not location:
            location = "Hyderabad"
        
        log.info("Extracted location", location=location, job_id=job_id)
        
        # Define fallback function for custom implementation
        async def custom_weather_func(location: str):
            # Call the weather server
            tool_server_url = "http://weather_server:8006/execute/get_weather"
            payload = {
                "location": location,
                "user_id": user_id
            }
            response = httpx.post(tool_server_url, json=payload, timeout=30)
            response.raise_for_status()
            return response.json()
        
        # Try MCP Gateway first, fallback to custom implementation
        result = await mcp_adapter.get_weather_with_fallback(
            location=location,
            custom_weather_func=custom_weather_func
        )
        
        if "error" in result:
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                f"❌ Weather error: {result['error']}"
            )
            return
        
        weather_info = result.get("weather", {})
        location = weather_info.get("location", "Unknown location")
        temperature = weather_info.get("temperature", "N/A")
        description = weather_info.get("description", "No description available")
        humidity = weather_info.get("humidity", "N/A")
        wind_speed = weather_info.get("wind_speed", "N/A")
        
        success_message = f"🌤️ **Weather in {location}:**\n"
        success_message += f"🌡️ Temperature: {temperature}\n"
        success_message += f"☁️ Conditions: {description}\n"
        success_message += f"💧 Humidity: {humidity}\n"
        success_message += f"💨 Wind Speed: {wind_speed}"
        
        await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
        
    except Exception as e:
        error_message = f"❌ Weather task error: {str(e)}"
        log.error("Weather task failed", error=str(e), job_id=job_id)
        
        await async_finalize_job_task(job_id, user_id, conversation_id, error_message)


async def async_direct_llm_task(
    job_id: str, user_id: str, conversation_id: str, user_query: str
) -> None:
    # Check if this is a simple greeting
    simple_greetings = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening", "howdy"]
    user_query_clean = user_query.lower().strip()
    
    # More robust greeting detection - check if it's a simple greeting or starts with one
    # Also ensure it's not a very long message (which might be an AI response being echoed back)
    is_simple_greeting = (
        (user_query_clean in simple_greetings or 
         user_query_clean.startswith(("hi ", "hello ", "hey ")) or
         user_query_clean in ["hi!", "hello!", "hey!"]) and
        len(user_query_clean) < 100  # Prevent long AI responses from being treated as greetings
    )
    
    # Debug logging with more details
    log.info(f"Greeting detection: query='{user_query_clean[:50]}...', length={len(user_query_clean)}, is_simple_greeting={is_simple_greeting}")
    
    if is_simple_greeting:
        # For simple greetings, use a direct response instead of the complex synthesis
        async with get_redis_context() as redis_client, get_db_session() as session:
            db_service = RealDatabaseService(session)
            redis_service = RealRedisService(redis_client)
            
            # Simple greeting response
            simple_response = "Hello! How can I help you today?"
            
            # Add to conversation history
            await db_service.add_chat_message(
                user_id=uuid.UUID(user_id),
                conversation_id=uuid.UUID(conversation_id),
                role="assistant",
                content=simple_response,
                job_id=uuid.UUID(job_id),
            )
            
            # Publish the response
            await redis_service.publish_job_update(
                uuid.UUID(job_id),
                {
                    "status": JobStateEnum.COMPLETED.value,
                    "result": simple_response,
                    "user_id": user_id,
                },
            )
    else:
        # For complex queries, use the full synthesis pipeline
        celery_app.send_task(
            "synthesize_info_task",
            kwargs={
                "job_id": job_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "user_query": user_query,
                "detected_intents": [],
                "context": [],
                "was_info_stored": False,
                "is_clarification_request": False,
                "conflicting_data": None,
            },
            queue="gpu"
        )


def _decompose_query(text: str) -> List[str]:
    sentences = re.split(r"([.!?])", text)
    sentences = ["".join(i) for i in zip(sentences[0::2], sentences[1::2])]
    final_queries: List[str] = []
    for sentence in sentences:
        sub_queries = re.split(
            r"\s+(?:and then|and also|and|then|also|after that)\s+",
            sentence,
            flags=re.IGNORECASE,
        )
        final_queries.extend([q.strip() for q in sub_queries if q.strip()])
    return final_queries if final_queries else [text]


def _detect_conflicts(query: str, context: List[str]) -> Optional[str]:
    if "lead engineer" in query.lower():
        names = {
            m.group(1)
            for doc in context
            for p in [re.compile(r"is ([A-Z][a-z]+)"), re.compile(r"([A-Z][a-z]+) is now")]
            for m in p.finditer(doc)
            if m
        }
        if len(names) > 1:
            return f"Conflicting lead engineer names found: {', '.join(sorted(list(names)))}."
    return None


# _verify_retrievable_context moved to gpu_heavy_tasks.py - CPU workers should not handle ML operations


async def async_resume_with_clarification_task(
    job_id: str, user_id: str, user_response: str
) -> None:
    log.info(
        "Resuming workflow with clarification.",
        job_id=job_id,
        user_response=user_response,
    )

    async with get_redis_context() as redis_client:
        redis_service = RealRedisService(redis_client)
        job_state = await redis_service.get_job_state(uuid.UUID(job_id))
        conversation_id = job_state.get("conversation_id") if job_state else None
        clarification_request_data = (
            job_state.get("clarification_request") if job_state else None
        )

    if not conversation_id:
        log.error(
            "Could not find conversation_id in job state. Cannot proceed.", job_id=job_id
        )
        await async_finalize_job_task(
            job_id,
            user_id,
            conversation_id_str=None,
            final_response="I'm sorry, a critical error occurred and I lost the context of our conversation.",
        )
        return

    if "no" in user_response.lower():
        await async_finalize_job_task(
            job_id, user_id, conversation_id, "Okay, cancelling the rest of the plan."
        )
        return

    if clarification_request_data:
        original_query = clarification_request_data.get("query_text", user_response)
        celery_app.send_task(
            "synthesize_info_task",
            kwargs={
                "job_id": job_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "user_query": original_query,
                "detected_intents": [],
                "context": [
                    f"Regarding the previous question, the user clarified: '{user_response}'"
                ],
                "was_info_stored": False,
                "is_clarification_request": True,
                "conflicting_data": None,
            },
            queue="gpu"
        )


async def async_finalize_job_task(
    job_id_str: str,
    user_id_str: str,
    conversation_id_str: Optional[str],
    final_response: str,
    follow_up_prompt: Optional[str] = None,
) -> None:
    job_id, user_id = uuid.UUID(job_id_str), uuid.UUID(user_id_str)
    conversation_id = None
    if conversation_id_str:
        try:
            conversation_id = uuid.UUID(conversation_id_str)
        except (ValueError, TypeError):
            conversation_id = None

    async with get_redis_context() as redis_client, get_db_session() as session:
        db_service = RealDatabaseService(session)
        redis_service = RealRedisService(redis_client)

        if follow_up_prompt:
            clarification_request = WSClarificationRequest(
                job_id=job_id,
                query_text=follow_up_prompt,
                options=["Yes, proceed.", "No, stop here."],
            )

            # Save job state for resume
            job_state_to_save = {
                "clarification_request": clarification_request.model_dump(mode="json"),
                "conversation_id": conversation_id_str,
            }
            await redis_service.set_job_state(str(job_id), job_state_to_save)

            update_payload = {
                "status": JobStateEnum.AWAITING_CLARIFICATION.value,
                "initial_response": final_response,
                "clarification_request": clarification_request.model_dump(mode="json"),
                "user_id": user_id_str,
            }
            await db_service.update_job_status(
                job_id, JobStateEnum.AWAITING_CLARIFICATION, result=update_payload
            )
            await redis_service.publish_job_update(job_id, {
                "status": JobStateEnum.AWAITING_CLARIFICATION.value,
                "result": final_response,  # Send clean text instead of raw JSON
                "user_id": user_id_str,
            })
            log.info(
                "Job paused for confirmation. Conversation context saved.",
                job_id=job_id_str,
            )
        else:
            result_payload = {"response": final_response, "follow_up_prompt": None}
            if conversation_id:
                await db_service.add_chat_message(
                    user_id=user_id,
                    conversation_id=conversation_id,
                    role="assistant",
                    content=final_response,
                    job_id=job_id,
                )
                await redis_service.add_message_to_history(
                    conversation_id=str(conversation_id),
                    message={"role": "assistant", "content": final_response},
                )

            await db_service.update_job_status(
                job_id, JobStateEnum.COMPLETED, result=result_payload
            )
            await redis_service.publish_job_update(
                job_id,
                {
                    "status": JobStateEnum.COMPLETED.value,
                    "result": final_response,  # Send clean text instead of raw JSON
                    "user_id": user_id_str,
                },
            )


# ==============================================================================
#  Celery Task Definitions (sync wrappers → persistent loop)
# ==============================================================================
@app.task(name="route_input_task", base=ResilientTask)
def route_input_task(
    job_id: str, user_id: str, job_in_dict: dict, conversation_id: str, is_personalization_enabled: bool
) -> None:
    _run(
        async_route_input_task(
            job_id, user_id, job_in_dict, conversation_id, is_personalization_enabled
        )
    )


@app.task(name="resume_with_clarification_task", base=ResilientTask)
def resume_with_clarification_task(job_id: str, user_id: str, user_response: str) -> None:
    _run(async_resume_with_clarification_task(job_id, user_id, user_response))


@app.task(name="web_search_task", base=ResilientTask)
def web_search_task(**kwargs) -> None:
    _run(async_web_search_task(**kwargs))


@app.task(name="reminder_task", base=ResilientTask)
def reminder_task(**kwargs) -> None:
    _run(async_reminder_task(**kwargs))


@app.task(name="calendar_task", base=ResilientTask)
def calendar_task(**kwargs) -> None:
    _run(async_calendar_task(**kwargs))


@app.task(name="file_operation_task", base=ResilientTask)
def file_operation_task(**kwargs) -> None:
    _run(async_file_operation_task(**kwargs))


@app.task(name="shell_command_task", base=ResilientTask)
def shell_command_task(**kwargs) -> None:
    _run(async_shell_command_task(**kwargs))


@app.task(name="automation_task", base=ResilientTask)
def automation_task(**kwargs) -> None:
    _run(async_automation_task(**kwargs))


@app.task(name="gmail_task", base=ResilientTask)
def gmail_task(**kwargs) -> None:
    _run(async_gmail_task(**kwargs))


@app.task(name="weather_task", base=ResilientTask)
def weather_task(**kwargs) -> None:
    _run(async_weather_task(**kwargs))


async def async_browser_automation_task(
    job_id: str, user_id: str, conversation_id: str, browser_request: str, original_text: str
) -> None:
    """
    Execute browser automation using MCP Gateway with fallback to custom implementation.
    """
    log.info("Executing browser automation task", job_id=job_id, browser_request=browser_request[:100])
    
    try:
        # Try MCP Gateway first
        from src.mcp_gateway.adapter import mcp_adapter
        
        # Extract URL or website name from the browser request
        url = None
        
        # Common website mappings
        website_mappings = {
            "youtube": "https://www.youtube.com",
            "google": "https://www.google.com",
            "facebook": "https://www.facebook.com",
            "twitter": "https://www.twitter.com",
            "x": "https://www.x.com",
            "instagram": "https://www.instagram.com",
            "linkedin": "https://www.linkedin.com",
            "github": "https://www.github.com",
            "stackoverflow": "https://www.stackoverflow.com",
            "reddit": "https://www.reddit.com",
            "amazon": "https://www.amazon.com",
            "netflix": "https://www.netflix.com",
            "spotify": "https://www.spotify.com"
        }
        
        # Try to extract website name or URL
        browser_request_lower = browser_request.lower()
        
        # Check for direct URL patterns (but be more strict)
        url_patterns = [
            r'https?://[^\s]+',
            r'www\.[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?:/[^\s]*)?',
            r'[a-zA-Z0-9-]+\.[a-zA-Z]{2,}(?:/[^\s]*)?'
        ]
        
        for pattern in url_patterns:
            match = re.search(pattern, browser_request)
            if match:
                potential_url = match.group(0)
                # Validate that it looks like a real URL (not just random words)
                if '.' in potential_url and not any(word in potential_url.lower() for word in ['play', 'search', 'find', 'video', 'song', 'music']):
                    url = potential_url
                    if not url.startswith(('http://', 'https://')):
                        url = 'https://' + url
                    break
        
        # If no URL found, try to match website names
        if not url:
            for website, website_url in website_mappings.items():
                if website in browser_request_lower:
                    url = website_url
                    break
        
        # If still no URL found, try to extract from original text
        if not url:
            original_lower = original_text.lower()
            for website, website_url in website_mappings.items():
                if website in original_lower:
                    url = website_url
                    break
        
        # If still no URL found, check if it's a complex query that should go to a search engine
        if not url:
            # For complex queries like "Play kantara trailer video", redirect to YouTube
            if any(word in browser_request_lower for word in ['play', 'video', 'trailer', 'song', 'music']):
                url = "https://www.youtube.com"
            elif any(word in browser_request_lower for word in ['search', 'find']):
                url = "https://www.google.com"
            else:
                # Last resort: use Google search
                url = "https://www.google.com"
        
        # Define fallback function for custom implementation
        async def custom_browser_func(url: str):
            # Call the browser server
            tool_server_url = "http://browser_server:8005/execute/open_url"
            
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    tool_server_url,
                    json={"url": url},
                    timeout=30.0
                )
                response.raise_for_status()
                return response.json()
        
        # Try MCP Gateway first, fallback to custom implementation
        result = await mcp_adapter.open_url_with_fallback(
            url=url,
            custom_browser_func=custom_browser_func
        )
        
        # Check if the response indicates frontend should handle the browser opening
        if result.get("frontend_handling"):
            success_message = f"🌐 Opening {url}..."
            log.info("Browser automation ready for frontend handling", job_id=job_id, url=url)
        else:
            success_message = f"🌐 Opened {url}"
            log.info("Browser automation completed", job_id=job_id, url=url)
        
        # Send response back to the user
        await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
        
        # If this is a browser automation request, send notification to orchestrator
        if result.get("frontend_handling") and result.get("url"):
            try:
                # Send HTTP notification to orchestrator (similar to reminder notifications)
                async with httpx.AsyncClient() as client:
                    notification_payload = {
                        "user_id": user_id,
                        "conversation_id": conversation_id,
                        "url": result["url"],
                        "message": f"Opening {result['url']} in your browser"
                    }
                    
                    # Send to orchestrator for WebSocket notification
                    orchestrator_url = "http://orchestrator:8010/browser-automation-notification"
                    response = await client.post(orchestrator_url, json=notification_payload, timeout=10.0)
                    
                    if response.status_code == 200:
                        log.info("Browser automation notification sent to orchestrator", job_id=job_id, url=result["url"])
                    else:
                        log.error("Failed to send browser automation notification to orchestrator", 
                                job_id=job_id, status=response.status_code, url=result["url"])
            except Exception as e:
                log.error("Failed to send browser automation notification to orchestrator", job_id=job_id, error=str(e))
        
    except Exception as e:
        error_message = f"❌ Browser automation error: {str(e)}"
        log.error("Browser automation task failed", job_id=job_id, error=str(e))
        
        await async_finalize_job_task(job_id, user_id, conversation_id, error_message)


@app.task(name="browser_automation_task", base=ResilientTask)
def browser_automation_task(**kwargs) -> None:
    _run(async_browser_automation_task(**kwargs))


async def async_multi_step_automation_task(
    job_id: str, user_id: str, conversation_id: str, automation_request: str, original_text: str
) -> None:
    """
    Execute multi-step automation tasks with timing and complex workflows.
    """
    log.info("Executing multi-step automation task", job_id=job_id, automation_request=automation_request[:100])
    
    try:
        # For now, treat multi-step automation as browser automation
        # This handles cases like "Play music on Spotify", "Play the latest Bollywood songs"
        # which should open the appropriate website
        
        # Extract the main action and target
        request_lower = automation_request.lower()
        
        # Map common music/entertainment requests to websites
        if any(word in request_lower for word in ["music", "song", "play", "spotify", "bollywood"]):
            if "spotify" in request_lower:
                url = "https://www.spotify.com"
            elif "youtube" in request_lower:
                url = "https://www.youtube.com"
            else:
                # Default to YouTube for music requests
                url = "https://www.youtube.com"
        elif any(word in request_lower for word in ["video", "trailer", "movie"]):
            url = "https://www.youtube.com"
        else:
            # Default fallback
            url = "https://www.google.com"
        
        # Call the browser server
        tool_server_url = "http://browser_server:8005/execute/open_url"
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                tool_server_url,
                json={"url": url},
                timeout=30.0
            )
            
            if response.status_code == 200:
                result = response.json()
                if result.get("frontend_handling"):
                    success_message = f"🎵 Opening {url} for your request..."
                    log.info("Multi-step automation ready for frontend handling", job_id=job_id, url=url)
                else:
                    success_message = f"🎵 Opened {url}"
                    log.info("Multi-step automation completed", job_id=job_id, url=url)
            else:
                success_message = f"❌ Failed to open {url} (Status: {response.status_code})"
                log.error("Multi-step automation failed", job_id=job_id, url=url, status=response.status_code)
        
        # Send response back to the user
        await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
        
        # Send notification to orchestrator if needed
        if result.get("frontend_handling") and result.get("url"):
            try:
                async with httpx.AsyncClient() as client:
                    notification_payload = {
                        "user_id": user_id,
                        "conversation_id": conversation_id,
                        "url": result["url"],
                        "message": f"Opening {result['url']} for your request"
                    }
                    
                    orchestrator_url = "http://orchestrator:8010/browser-automation-notification"
                    response = await client.post(orchestrator_url, json=notification_payload, timeout=10.0)
                    
                    if response.status_code == 200:
                        log.info("Multi-step automation notification sent to orchestrator", job_id=job_id, url=result["url"])
                    else:
                        log.error("Failed to send multi-step automation notification to orchestrator", 
                                job_id=job_id, status=response.status_code, url=result["url"])
            except Exception as e:
                log.error("Failed to send multi-step automation notification to orchestrator", job_id=job_id, error=str(e))
        
    except Exception as e:
        error_message = f"❌ Multi-step automation error: {str(e)}"
        log.error("Multi-step automation task failed", job_id=job_id, error=str(e))
        
        await async_finalize_job_task(job_id, user_id, conversation_id, error_message)


@app.task(name="multi_step_automation_task", base=ResilientTask)
def multi_step_automation_task(**kwargs) -> None:
    _run(async_multi_step_automation_task(**kwargs))


@app.task(name="direct_llm_task", base=ResilientTask)
def direct_llm_task(**kwargs) -> None:
    _run(async_direct_llm_task(**kwargs))


@app.task(name="finalize_job_task", base=ResilientTask)
def finalize_job_task(**kwargs) -> None:
    _run(async_finalize_job_task(**kwargs))
