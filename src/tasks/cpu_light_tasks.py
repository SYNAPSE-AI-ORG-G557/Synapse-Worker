# src/tasks/cpu_light_tasks.py
from __future__ import annotations

import uuid
import re
import httpx
import json
import asyncio
from typing import Optional, List

from src.worker import app, ResilientTask
from src.schemas.job import JobCreate, JobStateEnum
from src.schemas.websocket import WSClarificationRequest
from src.services.clarification_engine import clarification_engine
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
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(tool_server_url, json={"query": search_query})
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
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(tool_server_url, json=payload)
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
    Execute calendar event creation using raw user query - let calendar server handle parsing.
    """
    log.info("Executing calendar task", job_id=job_id, calendar_request=calendar_request)
    
    try:
        # Send raw user query to calendar server - it has robust natural language parsing
        log.info("Sending raw calendar request to server for parsing", calendar_request=calendar_request, job_id=job_id)
        
        # Create auth token
        user_auth_token = create_internal_service_token(user_id)
        
        # OPTIMIZATION: Direct tool server call - bypass Tooling Engine router entirely
        # This eliminates the dual routing confusion: Worker Router → Tool Server (instead of Worker Router → Tooling Router → Tool Server)
        log.info("Attempting calendar event creation with raw query (OPTIMIZED - direct routing)", calendar_request=calendar_request, job_id=job_id)
        
        tool_server_url = "http://google_calendar_server:8007/execute/create_event_from_request"
        payload = {
            "user_auth_token": user_auth_token,
            "calendar_request": calendar_request  # Send raw query instead of structured data
        }
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(tool_server_url, json=payload)
            response.raise_for_status()
            result = response.json()
        log.info("Calendar event created via direct tool server (OPTIMIZED)", result=result, job_id=job_id)
        
        log.info("Calendar event creation result", result=result, job_id=job_id)
        
        # Handle MCP Gateway response format: {"result": {...}, "error": null}
        if "error" in result and result["error"] is not None:
            log.error("Calendar event creation failed", error=result['error'], job_id=job_id)
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                f"❌ Calendar event creation error: {result['error']}"
            )
            return
        
        # Handle direct tool server response format: {"status": "success", ...}
        if "error" in result and result.get("error"):
            log.error("Calendar event creation failed", error=result['error'], job_id=job_id)
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                f"❌ Calendar event creation error: {result['error']}"
            )
            return
        
        # Extract event details from response for better success message
        event_details = None
        
        # Handle both MCP Gateway and direct tool server response formats
        if "result" in result and isinstance(result["result"], dict):
            if "event_details" in result["result"]:
                event_details = result["result"]["event_details"]
            elif "status" in result["result"] and result["result"]["status"] == "success":
                event_details = result["result"].get("event_details")
        elif "status" in result and result["status"] == "success" and "event_details" in result:
            # Direct tool server response format
            event_details = result["event_details"]
        
        if event_details and isinstance(event_details, dict):
            # Extract meaningful information from Google Calendar response
            summary = event_details.get("summary", "Scheduled Event")
            start_time = event_details.get("start", {})
            
            if "dateTime" in start_time:
                # Parse the datetime to show user-friendly format
                from datetime import datetime
                import pytz
                try:
                    dt = datetime.fromisoformat(start_time["dateTime"].replace("Z", "+00:00"))
                    ist = pytz.timezone('Asia/Kolkata')
                    local_time = dt.astimezone(ist)
                    time_str = local_time.strftime("%A, %B %d at %I:%M %p")
                except Exception as e:
                    log.warning("Failed to parse datetime", error=str(e), datetime=start_time["dateTime"])
                    time_str = start_time["dateTime"]
            elif "date" in start_time:
                time_str = f"All day on {start_time['date']}"
            else:
                time_str = "scheduled time"
            
            success_message = f"✅ Calendar event '{summary}' scheduled for {time_str}"
            log.info("Using parsed event details for success message", summary=summary, time_str=time_str)
        else:
            # Fallback to generic message
            success_message = f"✅ Calendar event created successfully from: '{calendar_request}'"
            log.warning("Could not extract event details, using generic message", result_keys=list(result.keys()) if isinstance(result, dict) else "not_dict")
        
        log.info("Calendar event creation successful", success_message=success_message, job_id=job_id)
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
    Execute file operations using structured input via LLM parsing.
    """
    log.info("Executing file operation task", job_id=job_id, file_operation=file_operation[:100])
    
    try:
        # Use LLM to parse the file operation into structured format
        from src.services.real.llm_service import get_llm_service
        
        llm_service = get_llm_service()
        
        # Create a prompt to extract structured file operation data
        parse_prompt = f"""
You are a file operation parser. Extract the filename and content from the user's request.

User request: "{file_operation}"

CRITICAL: Return ONLY a valid JSON object. No comments, no explanations, no extra text.

Return this exact JSON structure:
{{
    "operation": "create" or "read" or "delete" or "list",
    "filename": "filename.ext",
    "content": "content text"
}}

Rules:
- For "create" operations: extract both filename and content
- For "read" operations: extract filename, set content to ""
- For "delete" operations: extract filename, set content to ""
- For "list" operations: set filename to "", set content to ""
- Filename must include extension (e.g., .txt, .md, .json, .py) except for list operations
- Content should be the exact text to write (empty for read/delete/list)
- If deleting multiple files, use "delete" operation with filename as pattern
- Return ONLY the JSON object, nothing else

Examples:
"Create a file called notes.txt with the content 'My daily notes'" -> {{"operation": "create", "filename": "notes.txt", "content": "My daily notes"}}
"read notes.txt" -> {{"operation": "read", "filename": "notes.txt", "content": ""}}
"delete all reminder files" -> {{"operation": "delete", "filename": "*reminder*", "content": ""}}
"list all files in my directory" -> {{"operation": "list", "filename": "", "content": ""}}
"show my files" -> {{"operation": "list", "filename": "", "content": ""}}

JSON:"""
        
        # Get structured response from LLM
        llm_response = await llm_service.generate_response(prompt=parse_prompt)
        response_text = llm_response.get("text", "").strip()
        
        # Parse the JSON response
        try:
            import json
            import re
            
            # Clean the response text - remove comments and extra whitespace
            cleaned_text = response_text.strip()
            
            # Remove JSON comments (// style)
            cleaned_text = re.sub(r'//.*$', '', cleaned_text, flags=re.MULTILINE)
            
            # Extract JSON from response (handle code fences or extra text)
            json_start = cleaned_text.find('{')
            if json_start >= 0:
                # Find the matching closing brace
                brace_count = 0
                json_end = json_start
                for i, char in enumerate(cleaned_text[json_start:], json_start):
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            json_end = i + 1
                            break
        
                if brace_count == 0:  # Found matching braces
                    json_text = cleaned_text[json_start:json_end]
                    # Clean up any remaining issues
                    json_text = re.sub(r',\s*}', '}', json_text)  # Remove trailing commas
                    json_text = re.sub(r',\s*]', ']', json_text)  # Remove trailing commas in arrays
                    parsed_data = json.loads(json_text)
                else:
                    raise ValueError("No matching closing brace found in JSON")
            else:
                raise ValueError("No valid JSON found in response")
        except Exception as e:
            log.error("Failed to parse LLM response", error=str(e), response=response_text, job_id=job_id)
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                "I couldn't understand the file operation. Please specify both filename and content clearly."
            )
            return
        
        operation = parsed_data.get("operation", "")
        if operation is None:
            operation = ""
        operation = operation.lower()
        filename = parsed_data.get("filename", "")
        content = parsed_data.get("content", "")
        
        log.info("Parsed file operation", operation=operation, filename=filename, content_preview=content[:50], job_id=job_id)
        
        if operation == "create" and filename and content:
            # OPTIMIZATION: Direct tool server call - bypass Tooling Engine router entirely
            # This eliminates the dual routing confusion: Worker Router → Tool Server (instead of Worker Router → Tooling Router → Tool Server)
            try:
                log.info("Attempting file creation (OPTIMIZED - direct routing)", filename=filename, content_preview=content[:50], job_id=job_id)
                
                tool_server_url = "http://file_access_server:8002/execute/create_file"
                payload = {"filename": filename, "content": content}
                response = httpx.post(tool_server_url, json=payload, timeout=30)
                response.raise_for_status()
                result = response.json()
                log.info("File created via direct tool server (OPTIMIZED)", result=result, job_id=job_id)
                
                log.info("File creation result", result=result, job_id=job_id)
                
                if "error" in result:
                    log.error("File creation failed", error=result['error'], job_id=job_id)
                    await async_finalize_job_task(
                        job_id, user_id, conversation_id,
                        f"❌ File creation error: {result['error']}"
                    )
                    return
                
                success_message = f"📝 Created {filename} with content: {content}"
                log.info("File creation successful", success_message=success_message, job_id=job_id)
                await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
                
            except Exception as e:
                log.error("File creation failed", error=str(e), job_id=job_id)
                await async_finalize_job_task(
                    job_id, user_id, conversation_id,
                    f"I couldn't create the file: {str(e)}"
                )
        
        elif operation == "read" and filename:
            # Read operation
            try:
                tool_server_url = "http://file_access_server:8002/execute/read_file"
                payload = {"path": filename}
                response = httpx.post(tool_server_url, json=payload, timeout=30)
                response.raise_for_status()
                result = response.json()
                
                if "content" in result:
                    file_content = result['content']
                    success_message = f"📄 **{filename}**:\n```\n{file_content}\n```"
                else:
                    success_message = f"❌ Error reading file: {result.get('error', 'Unknown error')}"
                
                await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
                
            except Exception as e:
                log.error("File read failed", error=str(e), job_id=job_id)
                await async_finalize_job_task(
                    job_id, user_id, conversation_id,
                    f"I couldn't read the file: {str(e)}"
                )
        
        elif operation == "delete" and filename:
            # Delete operation
            try:
                log.info("Attempting file deletion", filename=filename, job_id=job_id)
                
                # Handle wildcard patterns for multiple file deletion
                if "*" in filename:
                    # List files first to find matches
                    list_url = "http://file_access_server:8002/list_files"
                    list_response = httpx.get(list_url, timeout=30)
                    list_response.raise_for_status()
                    files_result = list_response.json()
                    
                    if "files" in files_result:
                        import fnmatch
                        pattern = filename.replace("*", "*")  # Ensure proper wildcard
                        # Extract filenames from the file objects
                        file_names = [f["name"] if isinstance(f, dict) else f for f in files_result["files"]]
                        matching_files = [f for f in file_names if fnmatch.fnmatch(f, pattern)]
                        
                        if matching_files:
                            deleted_count = 0
                            for file_to_delete in matching_files:
                                try:
                                    delete_url = "http://file_access_server:8002/execute/delete_file"
                                    delete_payload = {"path": file_to_delete}
                                    delete_response = httpx.post(delete_url, json=delete_payload, timeout=30)
                                    delete_response.raise_for_status()
                                    deleted_count += 1
                                except Exception as e:
                                    log.warning(f"Failed to delete {file_to_delete}", error=str(e), job_id=job_id)
                            
                            success_message = f"🗑️ Deleted {deleted_count} file(s) matching pattern '{filename}'"
                        else:
                            success_message = f"📁 No files found matching pattern '{filename}'"
                    else:
                        success_message = f"❌ Error listing files: {files_result.get('error', 'Unknown error')}"
                else:
                    # Single file deletion
                    delete_url = "http://file_access_server:8002/execute/delete_file"
                    delete_payload = {"path": filename}
                    delete_response = httpx.post(delete_url, json=delete_payload, timeout=30)
                    delete_response.raise_for_status()
                    result = delete_response.json()
                    
                    if "error" in result:
                        success_message = f"❌ Error deleting file: {result['error']}"
                    else:
                        success_message = f"🗑️ Deleted file: {filename}"
                
                await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
                
            except Exception as e:
                log.error("File deletion failed", error=str(e), job_id=job_id)
                await async_finalize_job_task(
                    job_id, user_id, conversation_id,
                    f"I couldn't delete the file(s): {str(e)}"
                )
        
        elif operation == "list" or (not operation and ("list" in file_operation.lower() or "show" in file_operation.lower() or "directory" in file_operation.lower())):
            # List files operation
            try:
                log.info("Attempting to list files", job_id=job_id)
                
                # Try MCP Gateway first, fallback to direct tool server call
                try:
                    mcp_gateway_url = "http://synapse-mcp-gateway:8000/tools/list_files/call"
                    response = httpx.post(mcp_gateway_url, json={}, timeout=30)
                    response.raise_for_status()
                    result = response.json()
                    log.info("Files listed via MCP Gateway", result=result, job_id=job_id)
                except Exception as e:
                    log.warning("MCP Gateway failed, trying direct tool server", error=str(e), job_id=job_id)
                    # Fallback to direct tool server call
                    tool_server_url = "http://file_access_server:8002/list_files"
                    response = httpx.get(tool_server_url, timeout=30)
                    response.raise_for_status()
                    result = response.json()
                    log.info("Files listed via direct tool server", result=result, job_id=job_id)
                
                if "files" in result and result["files"]:
                    files_list = result["files"]
                    if isinstance(files_list, list):
                        # Extract filenames from file objects
                        file_names = [f["name"] if isinstance(f, dict) else f for f in files_list]
                        files_text = "\n".join([f"📄 {file}" for file in file_names])
                        success_message = f"📁 **Files in your directory:**\n\n{files_text}"
                    else:
                        success_message = f"📁 **Files in your directory:**\n\n{files_list}"
                elif "error" in result:
                    success_message = f"❌ Error listing files: {result['error']}"
                else:
                    success_message = "📁 Your directory is empty."
                
                await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
                
            except Exception as e:
                log.error("File listing failed", error=str(e), job_id=job_id)
                await async_finalize_job_task(
                    job_id, user_id, conversation_id,
                    f"I couldn't list the files: {str(e)}"
                )
        
        elif operation == "error":
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                "I need both a filename (with extension like .txt) and content to create a file. Please specify both clearly."
            )
        
        else:
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                "I can help you read, write, delete, or list files. Please specify what you'd like to do."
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
        
        # OPTIMIZATION: Direct tool server call - bypass Tooling Engine router entirely
        # This eliminates the dual routing confusion: Worker Router → Tool Server (instead of Worker Router → Tooling Router → Tool Server)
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
        log.info("Email sent via direct tool server (OPTIMIZED)", result=result, job_id=job_id)
        
        # Handle MCP Gateway response format: {"result": {...}, "error": null}
        if "error" in result and result["error"] is not None:
            log.error("Email sending failed", error=result['error'], job_id=job_id)
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                f"❌ Email sending error: {result['error']}"
            )
            return
        
        # Handle direct tool server response format: {"status": "success", ...}
        if "error" in result and result.get("error"):
            log.error("Email sending failed", error=result['error'], job_id=job_id)
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                f"❌ Email sending error: {result['error']}"
            )
            return
        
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
        
        # OPTIMIZATION: Direct tool server call - bypass Tooling Engine router entirely
        # This eliminates the dual routing confusion: Worker Router → Tool Server (instead of Worker Router → Tooling Router → Tool Server)
        tool_server_url = "http://weather_server:8006/execute/get_weather"
        payload = {
            "location": location,
            "user_id": user_id
        }
        response = httpx.post(tool_server_url, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        log.info("Weather retrieved via direct tool server (OPTIMIZED)", result=result, job_id=job_id)
        
        if result.get("error"):
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                f"❌ Weather error: {result['error']}"
            )
            return
        
        weather_info = result.get("result", {}).get("weather", {})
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

        result_payload = {"response": final_response}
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
    Execute browser automation using the new universal browser automation system.
    OPTIMIZED: Direct tool server routing - bypasses Tooling Engine router to eliminate dual routing confusion.
    """
    log.info("Executing browser automation task (OPTIMIZED - direct routing)", job_id=job_id, browser_request=browser_request[:100])
    
    # Try to parse structured details from LLM router
    parsed_details = None
    try:
        # Check if browser_request is a JSON string (from LLM router)
        if browser_request.startswith('{') and browser_request.endswith('}'):
            parsed_details = json.loads(browser_request)
            log.info("Parsed structured details from LLM router", details=parsed_details, job_id=job_id)
    except Exception as e:
        log.info("Could not parse structured details, using original request", error=str(e), job_id=job_id)
    
    try:
        # Create auth token
        user_auth_token = create_internal_service_token(user_id)
        
        # OPTIMIZATION: Direct tool server call - bypass Tooling Engine router entirely
        # This eliminates the dual routing confusion: Worker Router → Tool Server (instead of Worker Router → Tooling Router → Tool Server)
        tool_server_url = "http://browser_server:8005/execute/browser_automation"
        payload = {
            "user_auth_token": user_auth_token,
            "user_request": browser_request
        }
        response = httpx.post(tool_server_url, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        log.info("Browser automation via direct tool server (OPTIMIZED)", result=result, job_id=job_id)
        
        # Handle MCP Gateway response format: {"result": {...}, "error": null}
        if "error" in result and result["error"] is not None:
            log.error("Browser automation failed", error=result['error'], job_id=job_id)
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                f"❌ Browser automation error: {result['error']}"
            )
            return
        
        # Handle direct tool server response format: {"status": "success", ...}
        if "error" in result and result.get("error"):
            log.error("Browser automation failed", error=result['error'], job_id=job_id)
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                f"❌ Browser automation error: {result['error']}"
            )
            return
        
        # Extract the actual result from MCP Gateway response
        actual_result = result.get("result", result)
        
        # If this is a browser automation request, send browser automation message via Redis
        if actual_result.get("url"):
            try:
                # Send browser automation message via Redis (same as other notifications)
                browser_message = {
                    "type": "browser_automation",
                    "content": {
                        "url": actual_result["url"],
                        "message": actual_result.get("message", f"Opening {actual_result['url']} in your browser"),
                        "action": actual_result.get("action", "open_browser"),
                        "platform": actual_result.get("platform", "web"),
                        "query": actual_result.get("query"),
                        "delay_seconds": actual_result.get("delay_seconds"),
                        "intent_summary": actual_result.get("intent_summary")
                    },
                    "user_id": user_id,
                    "conversation_id": conversation_id,
                    "job_id": job_id
                }
                
                # Send to Redis for WebSocket notification
                async with get_redis_context() as redis_client:
                    await redis_client.publish("job-updates", json.dumps(browser_message))
                log.info("Browser automation message sent via Redis", job_id=job_id, url=actual_result["url"])
            except Exception as e:
                log.error("Error sending browser automation message", error=str(e), job_id=job_id)
        
        # Prepare success message
        success_message = actual_result.get("message", f"✅ Browser automation completed: {browser_request}")
        
        log.info("Browser automation successful", success_message=success_message, job_id=job_id)
        await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
        
    except Exception as e:
        log.error("Browser automation task failed", error=str(e), job_id=job_id)
        error_message = f"I couldn't complete the browser automation: {str(e)}"
        await async_finalize_job_task(job_id, user_id, conversation_id, error_message)


@app.task(name="browser_automation_task", base=ResilientTask)
def browser_automation_task(**kwargs) -> None:
    _run(async_browser_automation_task(**kwargs))


# REMOVED: async_multi_step_automation_task - use async_jarvis_automation_task instead


# REMOVED: multi_step_automation_task - use jarvis_automation_task instead


async def async_jarvis_automation_task(
    job_id: str, user_id: str, conversation_id: str, jarvis_request: str, original_text: str
) -> None:
    """
    Execute Jarvis-like intelligent automation with multi-step workflows and server integration.
    OPTIMIZED: Direct tool server routing - bypasses Tooling Engine router to eliminate dual routing confusion.
    """
    log.info("Executing Jarvis automation task (OPTIMIZED - direct routing)", job_id=job_id, jarvis_request=jarvis_request[:100])
    
    try:
        user_auth_token = create_internal_service_token(user_id)
        
        # OPTIMIZATION: Direct tool server call - bypass Tooling Engine router entirely
        # This eliminates the dual routing confusion: Worker Router → Tool Server (instead of Worker Router → Tooling Router → Tool Server)
        tool_server_url = "http://jarvis_automation_server:8012/execute/jarvis_automation"
        payload = {
            "user_request": jarvis_request,
            "user_auth_token": user_auth_token,
            "user_id": user_id
        }
        async with httpx.AsyncClient() as client:
            response = await client.post(tool_server_url, json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()
        log.info("Jarvis automation via direct tool server (OPTIMIZED)", result=result, job_id=job_id)
        
        # Handle MCP Gateway response format: {"result": {...}, "error": null}
        if "error" in result and result["error"] is not None:
            log.error("Jarvis automation failed", error=result['error'], job_id=job_id)
            await async_finalize_job_task(
                job_id, user_id, conversation_id,
                f"❌ Jarvis automation error: {result['error']}"
            )
            return
        
        # Extract actual result from MCP Gateway response if present
        if "result" in result and isinstance(result["result"], dict):
            final_result = result["result"]
        else:
            final_result = result # Direct tool server response
        
        # Handle browser automation steps
        if final_result.get("frontend_handling") and final_result.get("url"):
            success_message = final_result.get("message", f"🤖 Jarvis automation: {jarvis_request}")
            log.info("Jarvis automation ready for frontend handling", job_id=job_id, url=final_result['url'])
            
            try:
                # Send browser automation message via Redis for WebSocket notification
                browser_message = {
                    "type": "browser_automation",
                    "content": {
                        "url": final_result["url"],
                        "message": success_message,
                        "action": final_result.get("action", "jarvis_automation"),
                        "automation_type": final_result.get("automation_type", "jarvis"),
                        "new_window": True,
                        "auto_play": final_result.get("auto_play", False),
                        "instructions": final_result.get("instructions", {})
                    },
                    "user_id": user_id,
                    "conversation_id": conversation_id,
                    "job_id": job_id
                }
                
                async with get_redis_context() as redis_client:
                    await redis_client.publish("job-updates", json.dumps(browser_message))
                log.info("Jarvis automation message sent via Redis", job_id=job_id, url=final_result["url"])
            except Exception as e:
                log.error("Error sending Jarvis automation message via Redis", error=str(e), job_id=job_id)
                await async_finalize_job_task(
                    job_id, user_id, conversation_id,
                    f"❌ Jarvis automation error (Redis publish failed): {str(e)}"
                )
                return
        else:
            success_message = final_result.get("message", f"🤖 Jarvis automation completed: {jarvis_request}")
            log.info("Jarvis automation completed (no frontend handling)", job_id=job_id, result=final_result)
        
        await async_finalize_job_task(job_id, user_id, conversation_id, success_message)
        
    except Exception as e:
        log.error("Jarvis automation task failed", error=str(e), job_id=job_id)
        await async_finalize_job_task(
            job_id, user_id, conversation_id,
            f"I couldn't complete the Jarvis automation: {str(e)}"
        )


@app.task(name="jarvis_automation_task", base=ResilientTask)
def jarvis_automation_task(**kwargs) -> None:
    _run(async_jarvis_automation_task(**kwargs))


async def async_real_browser_automation_task(
    job_id: str, user_id: str, conversation_id: str, browser_request: str, original_text: str
) -> None:
    """
    Execute automation using local MCP Chatbot (browser, notion, database, windows, airbnb).
    Routes to local MCP bridge service for full MCP chatbot integration.
    """
    log.info("Executing MCP automation task (LOCAL MCP)", job_id=job_id, browser_request=browser_request[:100])
    
    try:
        # Call the local MCP bridge service with auto-detection
        bridge_url = "http://localhost:8001/automation/real-browser"
        payload = {
            "user_request": browser_request,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "automation_type": "auto-detect"  # Let bridge auto-detect the type
        }
        
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(bridge_url, json=payload)
            response.raise_for_status()
            result = response.json()
        
        log.info("MCP automation via bridge", result=result, job_id=job_id)
        
        # Handle response
        if result.get("status") == "success":
            automation_result = result.get("result", {})
            if automation_result.get("status") == "success":
                automation_type = result.get('automation_type', 'automation')
                success_message = f"✅ **{automation_type.title()} Automation Completed**\n\n{automation_result.get('message', 'Automation executed successfully')}"
                await async_finalize_job_task(
                    job_id=job_id,
                    user_id=user_id,
                    conversation_id=conversation_id,
                    success=True,
                    result=success_message,
                    original_text=original_text
                )
            else:
                error_message = f"❌ **MCP Automation Failed**\n\n{automation_result.get('error', 'Unknown error occurred')}"
                await async_finalize_job_task(
                    job_id=job_id,
                    user_id=user_id,
                    conversation_id=conversation_id,
                    success=False,
                    result=error_message,
                    original_text=original_text
                )
        else:
            error_message = f"❌ **MCP Bridge Error**\n\n{result.get('detail', 'Bridge service error')}"
            await async_finalize_job_task(
                job_id=job_id,
                user_id=user_id,
                conversation_id=conversation_id,
                success=False,
                result=error_message,
                original_text=original_text
            )
            
    except httpx.TimeoutException:
        error_message = "❌ **MCP Automation Timeout**\n\nMCP bridge service did not respond within 60 seconds. Please try again."
        await async_finalize_job_task(
            job_id=job_id,
            user_id=user_id,
            conversation_id=conversation_id,
            success=False,
            result=error_message,
            original_text=original_text
        )
    except httpx.ConnectError:
        error_message = "❌ **MCP Bridge Connection Error**\n\nCannot connect to MCP bridge service on localhost:8001. Please ensure the bridge service is running."
        await async_finalize_job_task(
            job_id=job_id,
            user_id=user_id,
            conversation_id=conversation_id,
            success=False,
            result=error_message,
            original_text=original_text
        )
    except Exception as e:
        log.error("MCP automation task failed", error=str(e), job_id=job_id)
        error_message = f"❌ **MCP Automation Error**\n\n{str(e)}"
        await async_finalize_job_task(
            job_id=job_id,
            user_id=user_id,
            conversation_id=conversation_id,
            success=False,
            result=error_message,
            original_text=original_text
        )


@app.task(name="real_browser_automation_task", base=ResilientTask)
def real_browser_automation_task(**kwargs) -> None:
    _run(async_real_browser_automation_task(**kwargs))


async def async_notion_automation_task(
    job_id: str, user_id: str, conversation_id: str, notion_request: str, original_text: str
) -> None:
    """Execute Notion automation using MCP Chatbot"""
    log.info("Executing Notion automation task", job_id=job_id, notion_request=notion_request[:100])
    
    try:
        bridge_url = "http://localhost:8001/automation/notion"
        payload = {
            "user_request": notion_request,
            "user_id": user_id,
            "conversation_id": conversation_id
        }
        
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(bridge_url, json=payload)
            response.raise_for_status()
            result = response.json()
        
        log.info("Notion automation via MCP bridge", result=result, job_id=job_id)
        
        if result.get("status") == "success":
            automation_result = result.get("result", {})
            if automation_result.get("status") == "success":
                success_message = f"✅ **Notion Automation Completed**\n\n{automation_result.get('message', 'Notion operation executed successfully')}"
                await async_finalize_job_task(
                    job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                    success=True, result=success_message, original_text=original_text
                )
            else:
                error_message = f"❌ **Notion Automation Failed**\n\n{automation_result.get('error', 'Unknown error occurred')}"
                await async_finalize_job_task(
                    job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                    success=False, result=error_message, original_text=original_text
                )
        else:
            error_message = f"❌ **MCP Bridge Error**\n\n{result.get('detail', 'Bridge service error')}"
            await async_finalize_job_task(
                job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                success=False, result=error_message, original_text=original_text
            )
            
    except Exception as e:
        log.error("Notion automation task failed", error=str(e), job_id=job_id)
        error_message = f"❌ **Notion Automation Error**\n\n{str(e)}"
        await async_finalize_job_task(
            job_id=job_id, user_id=user_id, conversation_id=conversation_id,
            success=False, result=error_message, original_text=original_text
        )


@app.task(name="notion_automation_task", base=ResilientTask)
def notion_automation_task(**kwargs) -> None:
    _run(async_notion_automation_task(**kwargs))


async def async_database_automation_task(
    job_id: str, user_id: str, conversation_id: str, database_request: str, original_text: str
) -> None:
    """Execute database automation using MCP Chatbot"""
    log.info("Executing database automation task", job_id=job_id, database_request=database_request[:100])
    
    try:
        bridge_url = "http://localhost:8001/automation/database"
        payload = {
            "user_request": database_request,
            "user_id": user_id,
            "conversation_id": conversation_id
        }
        
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(bridge_url, json=payload)
            response.raise_for_status()
            result = response.json()
        
        log.info("Database automation via MCP bridge", result=result, job_id=job_id)
        
        if result.get("status") == "success":
            automation_result = result.get("result", {})
            if automation_result.get("status") == "success":
                success_message = f"✅ **Database Automation Completed**\n\n{automation_result.get('message', 'Database operation executed successfully')}"
                await async_finalize_job_task(
                    job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                    success=True, result=success_message, original_text=original_text
                )
            else:
                error_message = f"❌ **Database Automation Failed**\n\n{automation_result.get('error', 'Unknown error occurred')}"
                await async_finalize_job_task(
                    job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                    success=False, result=error_message, original_text=original_text
                )
        else:
            error_message = f"❌ **MCP Bridge Error**\n\n{result.get('detail', 'Bridge service error')}"
            await async_finalize_job_task(
                job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                success=False, result=error_message, original_text=original_text
            )
            
    except Exception as e:
        log.error("Database automation task failed", error=str(e), job_id=job_id)
        error_message = f"❌ **Database Automation Error**\n\n{str(e)}"
        await async_finalize_job_task(
            job_id=job_id, user_id=user_id, conversation_id=conversation_id,
            success=False, result=error_message, original_text=original_text
        )


@app.task(name="database_automation_task", base=ResilientTask)
def database_automation_task(**kwargs) -> None:
    _run(async_database_automation_task(**kwargs))


async def async_windows_automation_task(
    job_id: str, user_id: str, conversation_id: str, windows_request: str, original_text: str
) -> None:
    """Execute Windows automation using MCP Chatbot"""
    log.info("Executing Windows automation task", job_id=job_id, windows_request=windows_request[:100])
    
    try:
        bridge_url = "http://localhost:8001/automation/windows"
        payload = {
            "user_request": windows_request,
            "user_id": user_id,
            "conversation_id": conversation_id
        }
        
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(bridge_url, json=payload)
            response.raise_for_status()
            result = response.json()
        
        log.info("Windows automation via MCP bridge", result=result, job_id=job_id)
        
        if result.get("status") == "success":
            automation_result = result.get("result", {})
            if automation_result.get("status") == "success":
                success_message = f"✅ **Windows Automation Completed**\n\n{automation_result.get('message', 'Windows operation executed successfully')}"
                await async_finalize_job_task(
                    job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                    success=True, result=success_message, original_text=original_text
                )
            else:
                error_message = f"❌ **Windows Automation Failed**\n\n{automation_result.get('error', 'Unknown error occurred')}"
                await async_finalize_job_task(
                    job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                    success=False, result=error_message, original_text=original_text
                )
        else:
            error_message = f"❌ **MCP Bridge Error**\n\n{result.get('detail', 'Bridge service error')}"
            await async_finalize_job_task(
                job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                success=False, result=error_message, original_text=original_text
            )
            
    except Exception as e:
        log.error("Windows automation task failed", error=str(e), job_id=job_id)
        error_message = f"❌ **Windows Automation Error**\n\n{str(e)}"
        await async_finalize_job_task(
            job_id=job_id, user_id=user_id, conversation_id=conversation_id,
            success=False, result=error_message, original_text=original_text
        )


@app.task(name="windows_automation_task", base=ResilientTask)
def windows_automation_task(**kwargs) -> None:
    _run(async_windows_automation_task(**kwargs))


async def async_airbnb_automation_task(
    job_id: str, user_id: str, conversation_id: str, airbnb_request: str, original_text: str
) -> None:
    """Execute Airbnb automation using MCP Chatbot"""
    log.info("Executing Airbnb automation task", job_id=job_id, airbnb_request=airbnb_request[:100])
    
    try:
        bridge_url = "http://localhost:8001/automation/airbnb"
        payload = {
            "user_request": airbnb_request,
            "user_id": user_id,
            "conversation_id": conversation_id
        }
        
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(bridge_url, json=payload)
            response.raise_for_status()
            result = response.json()
        
        log.info("Airbnb automation via MCP bridge", result=result, job_id=job_id)
        
        if result.get("status") == "success":
            automation_result = result.get("result", {})
            if automation_result.get("status") == "success":
                success_message = f"✅ **Airbnb Automation Completed**\n\n{automation_result.get('message', 'Airbnb operation executed successfully')}"
                await async_finalize_job_task(
                    job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                    success=True, result=success_message, original_text=original_text
                )
            else:
                error_message = f"❌ **Airbnb Automation Failed**\n\n{automation_result.get('error', 'Unknown error occurred')}"
                await async_finalize_job_task(
                    job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                    success=False, result=error_message, original_text=original_text
                )
        else:
            error_message = f"❌ **MCP Bridge Error**\n\n{result.get('detail', 'Bridge service error')}"
            await async_finalize_job_task(
                job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                success=False, result=error_message, original_text=original_text
            )
            
    except Exception as e:
        log.error("Airbnb automation task failed", error=str(e), job_id=job_id)
        error_message = f"❌ **Airbnb Automation Error**\n\n{str(e)}"
        await async_finalize_job_task(
            job_id=job_id, user_id=user_id, conversation_id=conversation_id,
            success=False, result=error_message, original_text=original_text
        )


@app.task(name="airbnb_automation_task", base=ResilientTask)
def airbnb_automation_task(**kwargs) -> None:
    _run(async_airbnb_automation_task(**kwargs))


async def async_google_drive_task(
    job_id: str, user_id: str, conversation_id: str, drive_request: str, original_text: str
) -> None:
    """Execute Google Drive operations using Tooling Engine"""
    log.info("Executing Google Drive task", job_id=job_id, drive_request=drive_request[:100])
    
    try:
        # Call Tooling Engine Google Drive server
        drive_url = "http://tooling_engine:8000/execute"
        
        # Parse the request to determine the operation
        request_lower = drive_request.lower()
        
        if "upload" in request_lower:
            operation = "upload_to_drive"
            # Extract file path from request (simplified parsing)
            file_path = "example.txt"  # This would need proper parsing
            payload = {
                "tool": operation,
                "args": {
                    "file_path": file_path,
                    "folder_id": "root",
                    "user_auth_token": user_id
                }
            }
        elif "download" in request_lower:
            operation = "download_from_drive"
            file_id = "example_file_id"  # This would need proper parsing
            payload = {
                "tool": operation,
                "args": {
                    "file_id": file_id,
                    "download_path": "./downloads/",
                    "user_auth_token": user_id
                }
            }
        elif "create" in request_lower and "folder" in request_lower:
            operation = "create_drive_folder"
            folder_name = "New Folder"  # This would need proper parsing
            payload = {
                "tool": operation,
                "args": {
                    "folder_name": folder_name,
                    "parent_folder_id": "root",
                    "user_auth_token": user_id
                }
            }
        elif "share" in request_lower:
            operation = "share_drive_file"
            file_id = "example_file_id"  # This would need proper parsing
            email = "example@email.com"  # This would need proper parsing
            payload = {
                "tool": operation,
                "args": {
                    "file_id": file_id,
                    "email": email,
                    "role": "reader",
                    "user_auth_token": user_id
                }
            }
        elif "sync" in request_lower:
            operation = "sync_drive"
            local_path = "./local_folder"  # This would need proper parsing
            payload = {
                "tool": operation,
                "args": {
                    "local_path": local_path,
                    "drive_folder_id": "root",
                    "user_auth_token": user_id
                }
            }
        else:
            operation = "list_drive_files"
            payload = {
                "tool": operation,
                "args": {
                    "folder_id": "root",
                    "user_auth_token": user_id
                }
            }
        
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(drive_url, json=payload)
            response.raise_for_status()
            result = response.json()
        
        log.info("Google Drive operation completed", result=result, job_id=job_id)
        
        if result.get("status") == "success":
            success_message = f"✅ **Google Drive Operation Completed**\n\n{result.get('action', 'Operation')} executed successfully"
            await async_finalize_job_task(
                job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                success=True, result=success_message, original_text=original_text
            )
        else:
            error_message = f"❌ **Google Drive Operation Failed**\n\n{result.get('error', 'Unknown error occurred')}"
            await async_finalize_job_task(
                job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                success=False, result=error_message, original_text=original_text
            )
            
    except Exception as e:
        log.error("Google Drive task failed", error=str(e), job_id=job_id)
        error_message = f"❌ **Google Drive Error**\n\n{str(e)}"
        await async_finalize_job_task(
            job_id=job_id, user_id=user_id, conversation_id=conversation_id,
            success=False, result=error_message, original_text=original_text
        )


@app.task(name="google_drive_task", base=ResilientTask)
def google_drive_task(**kwargs) -> None:
    _run(async_google_drive_task(**kwargs))


async def async_google_sheets_task(
    job_id: str, user_id: str, conversation_id: str, sheets_request: str, original_text: str
) -> None:
    """Execute Google Sheets operations using Tooling Engine"""
    log.info("Executing Google Sheets task", job_id=job_id, sheets_request=sheets_request[:100])
    
    try:
        # Call Tooling Engine Google Sheets server
        sheets_url = "http://tooling_engine:8000/execute"
        
        # Parse the request to determine the operation
        request_lower = sheets_request.lower()
        
        if "create" in request_lower and "spreadsheet" in request_lower:
            operation = "create_spreadsheet"
            title = "New Spreadsheet"  # This would need proper parsing
            payload = {
                "tool": operation,
                "args": {
                    "title": title,
                    "user_auth_token": user_id
                }
            }
        elif "update" in request_lower:
            operation = "update_sheet_data"
            spreadsheet_id = "example_spreadsheet_id"  # This would need proper parsing
            data = [["Header1", "Header2"], ["Data1", "Data2"]]  # This would need proper parsing
            payload = {
                "tool": operation,
                "args": {
                    "spreadsheet_id": spreadsheet_id,
                    "worksheet_name": "Sheet1",
                    "data": data,
                    "user_auth_token": user_id
                }
            }
        elif "get" in request_lower or "read" in request_lower:
            operation = "get_sheet_data"
            spreadsheet_id = "example_spreadsheet_id"  # This would need proper parsing
            payload = {
                "tool": operation,
                "args": {
                    "spreadsheet_id": spreadsheet_id,
                    "worksheet_name": "Sheet1",
                    "user_auth_token": user_id
                }
            }
        elif "append" in request_lower:
            operation = "append_sheet_data"
            spreadsheet_id = "example_spreadsheet_id"  # This would need proper parsing
            data = [["New Data1", "New Data2"]]  # This would need proper parsing
            payload = {
                "tool": operation,
                "args": {
                    "spreadsheet_id": spreadsheet_id,
                    "worksheet_name": "Sheet1",
                    "data": data,
                    "user_auth_token": user_id
                }
            }
        elif "add" in request_lower and "worksheet" in request_lower:
            operation = "add_worksheet"
            spreadsheet_id = "example_spreadsheet_id"  # This would need proper parsing
            worksheet_name = "New Sheet"  # This would need proper parsing
            payload = {
                "tool": operation,
                "args": {
                    "spreadsheet_id": spreadsheet_id,
                    "worksheet_name": worksheet_name,
                    "user_auth_token": user_id
                }
            }
        elif "share" in request_lower:
            operation = "share_spreadsheet"
            spreadsheet_id = "example_spreadsheet_id"  # This would need proper parsing
            email = "example@email.com"  # This would need proper parsing
            payload = {
                "tool": operation,
                "args": {
                    "spreadsheet_id": spreadsheet_id,
                    "email": email,
                    "role": "reader",
                    "user_auth_token": user_id
                }
            }
        elif "export" in request_lower and "csv" in request_lower:
            operation = "export_to_csv"
            spreadsheet_id = "example_spreadsheet_id"  # This would need proper parsing
            payload = {
                "tool": operation,
                "args": {
                    "spreadsheet_id": spreadsheet_id,
                    "worksheet_name": "Sheet1",
                    "format": "csv",
                    "user_auth_token": user_id
                }
            }
        elif "import" in request_lower and "csv" in request_lower:
            operation = "import_from_csv"
            spreadsheet_id = "example_spreadsheet_id"  # This would need proper parsing
            csv_data = "Header1,Header2\nData1,Data2"  # This would need proper parsing
            payload = {
                "tool": operation,
                "args": {
                    "spreadsheet_id": spreadsheet_id,
                    "worksheet_name": "Sheet1",
                    "csv_data": csv_data,
                    "user_auth_token": user_id
                }
            }
        else:
            # Default to getting sheet data
            operation = "get_sheet_data"
            spreadsheet_id = "example_spreadsheet_id"  # This would need proper parsing
            payload = {
                "tool": operation,
                "args": {
                    "spreadsheet_id": spreadsheet_id,
                    "worksheet_name": "Sheet1",
                    "user_auth_token": user_id
                }
            }
        
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(sheets_url, json=payload)
            response.raise_for_status()
            result = response.json()
        
        log.info("Google Sheets operation completed", result=result, job_id=job_id)
        
        if result.get("status") == "success":
            success_message = f"✅ **Google Sheets Operation Completed**\n\n{result.get('action', 'Operation')} executed successfully"
            await async_finalize_job_task(
                job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                success=True, result=success_message, original_text=original_text
            )
        else:
            error_message = f"❌ **Google Sheets Operation Failed**\n\n{result.get('error', 'Unknown error occurred')}"
            await async_finalize_job_task(
                job_id=job_id, user_id=user_id, conversation_id=conversation_id,
                success=False, result=error_message, original_text=original_text
            )
            
    except Exception as e:
        log.error("Google Sheets task failed", error=str(e), job_id=job_id)
        error_message = f"❌ **Google Sheets Error**\n\n{str(e)}"
        await async_finalize_job_task(
            job_id=job_id, user_id=user_id, conversation_id=conversation_id,
            success=False, result=error_message, original_text=original_text
        )


@app.task(name="google_sheets_task", base=ResilientTask)
def google_sheets_task(**kwargs) -> None:
    _run(async_google_sheets_task(**kwargs))


@app.task(name="direct_llm_task", base=ResilientTask)
def direct_llm_task(**kwargs) -> None:
    _run(async_direct_llm_task(**kwargs))


@app.task(name="finalize_job_task", base=ResilientTask)
def finalize_job_task(**kwargs) -> None:
    _run(async_finalize_job_task(**kwargs))
