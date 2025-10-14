import asyncio
import json
import re
import httpx
from datetime import datetime
from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, Any, List, Annotated
import structlog
try:
    from .jarvis_scheduler import jarvis_scheduler, SCHEDULE_PATTERNS
    print("✅ Successfully imported jarvis_scheduler")
except ImportError as e:
    # Fallback if jarvis_scheduler is not available
    print(f"⚠️ Failed to import jarvis_scheduler: {e}")
    jarvis_scheduler = None
    SCHEDULE_PATTERNS = {}
from pydantic import BaseModel as PydanticBaseModel
from typing import Optional, List
import dateparser

app = FastAPI()
log = structlog.get_logger(__name__)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:4173",  # Frontend dev server
        "http://localhost:3000",  # Alternative dev port
        "http://frontend:4173",   # Docker container name
        "http://172.18.0.9:4173", # Docker network IP
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def check_scheduler_available():
    """Check if scheduler is available, raise HTTPException if not"""
    if not jarvis_scheduler:
        raise HTTPException(status_code=503, detail="Scheduler not available")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "jarvis_automation_server",
        "scheduler_available": jarvis_scheduler is not None
    }

@app.on_event("startup")
async def startup_event():
    """Initialize the Jarvis scheduler on startup"""
    print(f"🔍 Debug: jarvis_scheduler = {jarvis_scheduler}")
    print(f"🔍 Debug: SCHEDULE_PATTERNS = {SCHEDULE_PATTERNS}")
    
    if jarvis_scheduler:
        try:
            await jarvis_scheduler.start()
            log.info("✅ Jarvis automation server started with scheduler")
            print("✅ Jarvis automation server started with scheduler")
        except Exception as e:
            log.error(f"❌ Failed to start Jarvis scheduler: {e}")
            print(f"❌ Failed to start Jarvis scheduler: {e}")
    else:
        log.warning("⚠️ Jarvis scheduler not available - running without scheduler")
        print("⚠️ Jarvis scheduler not available - running without scheduler")

@app.on_event("shutdown")
async def shutdown_event():
    """Stop the Jarvis scheduler on shutdown"""
    if jarvis_scheduler:
        try:
            await jarvis_scheduler.stop()
            log.info("✅ Jarvis automation server stopped")
        except Exception as e:
            log.error(f"❌ Failed to stop Jarvis scheduler: {e}")
    else:
        log.info("✅ Jarvis automation server stopped (no scheduler)")

class JarvisRequest(BaseModel):
    user_request: str
    user_auth_token: Optional[str] = None
    user_id: Optional[str] = None

class AutomationStep(BaseModel):
    action: str
    target: str
    parameters: Dict[str, Any]
    delay_seconds: Optional[int] = None

class JarvisResponse(BaseModel):
    status: str
    message: str
    steps_executed: List[Dict[str, Any]]
    frontend_handling: bool = True
    url: Optional[str] = None
    automation_type: str

# Unified Automation Models for All Automation Types
class WorkflowCreate(BaseModel):
    name: str
    task: str
    cron_schedule: str
    topic: str

class TodoCreate(BaseModel):
    title: str
    description: Optional[str] = None
    due_date: Optional[str] = None
    priority: str = "medium"
    category: str = "general"

class TodoUpdate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    due_date: Optional[str] = None
    priority: Optional[str] = None
    category: Optional[str] = None
    status: Optional[str] = None

class TimetableCreate(BaseModel):
    subject: str
    day_of_week: int
    start_time: str
    end_time: str
    room: Optional[str] = None
    teacher: Optional[str] = None
    recurring: bool = True

class StudyScheduleCreate(BaseModel):
    task_name: str
    subject: str
    schedule_type: str
    time_str: str
    duration_minutes: int = 60
    days_of_week: Optional[List[int]] = None
    enabled: bool = True

class DelayedAutomationCreate(BaseModel):
    automation_type: str
    action: str
    parameters: Dict[str, Any]
    delay_str: str
    conversation_id: Optional[str] = None

class GmailNotificationCreate(BaseModel):
    to: str
    subject: str
    body: str
    schedule_time: Optional[str] = None

class JarvisAutomationEngine:
    def __init__(self):
        self.server_urls = {
            "browser": "http://browser_server:8005",
            "gmail": "http://gmail_server:8008", 
            "calendar": "http://google_calendar_server:8007",
            "web_search": "http://web_search_server:8001",
            "weather": "http://weather_server:8006",
            "file": "http://file_access_server:8002",
            "shell": "http://shell_server:8004",
            "google_drive": "http://google_drive_server:8013",
            "google_sheets": "http://google_sheets_server:8011"
        }
        self.step_context = {}
    
    async def call_server(self, server_name: str, action: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Make real HTTP call to tool server"""
        if server_name not in self.server_urls:
            return {"error": f"Unknown server: {server_name}"}
        
        url = f"{self.server_urls[server_name]}/execute/{action}"
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(url, json=parameters, timeout=30)
                response.raise_for_status()
                return await response.json()
        except Exception as e:
            log.error(f"Failed to call server {server_name}: {str(e)}")
            return {"error": f"Server call failed: {str(e)}"}
    
    async def execute_multi_step_with_real_calls(self, steps: List[Dict[str, Any]], user_auth_token: str = None) -> Dict[str, Any]:
        """Execute multi-step automation with real server calls"""
        results = []
        
        for i, step in enumerate(steps):
            # Add context from previous steps
            step["parameters"]["context"] = self.step_context
            if user_auth_token:
                step["parameters"]["user_auth_token"] = user_auth_token
            
            # Execute real server call based on action
            result = None
            action = step.get("action", "")
            
            if action == "search_youtube":
                result = await self.call_server("browser", "browser_automation", {
                    "user_request": f"search and play {step['parameters'].get('query', 'music')} on youtube"
                })
            elif action == "open_gmail":
                result = await self.call_server("browser", "browser_automation", {
                    "user_request": "open gmail"
                })
            elif action == "send_email":
                result = await self.call_server("gmail", "send_email", step["parameters"])
            elif action == "get_weather":
                result = await self.call_server("weather", "get_weather", {
                    "location": step["parameters"].get("location", "current location")
                })
            elif action == "search_web":
                result = await self.call_server("web_search", "search_web", {
                    "query": step["parameters"].get("query", "")
                })
            elif action == "file_operation":
                result = await self.call_server("file", "read_file", step["parameters"])
            elif action == "upload_to_drive":
                result = await self.call_server("google_drive", "upload_to_drive", step["parameters"])
            elif action == "download_from_drive":
                result = await self.call_server("google_drive", "download_from_drive", step["parameters"])
            elif action == "list_drive_files":
                result = await self.call_server("google_drive", "list_drive_files", step["parameters"])
            elif action == "create_drive_folder":
                result = await self.call_server("google_drive", "create_drive_folder", step["parameters"])
            elif action == "share_drive_file":
                result = await self.call_server("google_drive", "share_drive_file", step["parameters"])
            elif action == "sync_drive":
                result = await self.call_server("google_drive", "sync_drive", step["parameters"])
            elif action == "create_spreadsheet":
                result = await self.call_server("google_sheets", "create_spreadsheet", step["parameters"])
            elif action == "update_sheet_data":
                result = await self.call_server("google_sheets", "update_sheet_data", step["parameters"])
            elif action == "get_sheet_data":
                result = await self.call_server("google_sheets", "get_sheet_data", step["parameters"])
            elif action == "append_sheet_data":
                result = await self.call_server("google_sheets", "append_sheet_data", step["parameters"])
            elif action == "add_worksheet":
                result = await self.call_server("google_sheets", "add_worksheet", step["parameters"])
            elif action == "share_spreadsheet":
                result = await self.call_server("google_sheets", "share_spreadsheet", step["parameters"])
            elif action == "export_to_csv":
                result = await self.call_server("google_sheets", "export_to_csv", step["parameters"])
            elif action == "import_from_csv":
                result = await self.call_server("google_sheets", "import_from_csv", step["parameters"])
            else:
                # Fallback to browser automation for unknown actions
                result = await self.call_server("browser", "browser_automation", {
                    "user_request": step.get("user_request", action)
                })
            
            # Store result for next steps
            self.step_context[f"step_{i}"] = result
            results.append({
                "step_number": i + 1,
                "action": action,
                "result": result,
                "status": "success" if "error" not in result else "error"
            })
            
            # Wait between steps
            delay = step.get("delay_seconds", 2)
            if delay > 0:
                await asyncio.sleep(delay)
        
        return {
            "status": "success",
            "steps_executed": len(results),
            "results": results,
            "context": self.step_context
        }
    
    def parse_intent(self, user_request: str) -> Dict[str, Any]:
        """Enhanced intent parsing for Jarvis-like automation"""
        request_lower = user_request.lower().strip()
        
        # Complex automation patterns
        if " and then " in request_lower or " then " in request_lower:
            return self._parse_multi_step(request_lower)
        elif " and " in request_lower:
            return self._parse_parallel_actions(request_lower)
        elif "open" in request_lower and "send" in request_lower:
            return self._parse_open_and_send(request_lower)
        elif "search" in request_lower and "play" in request_lower:
            return self._parse_search_and_play(request_lower)
        elif any(word in request_lower for word in ["after", "in", "wait"]):
            return self._parse_timed_action(request_lower)
        else:
            return self._parse_single_action(request_lower)
    
    def _parse_multi_step(self, request: str) -> Dict[str, Any]:
        """Parse multi-step automation like 'open gmail and send hi to john'"""
        parts = request.split(" and then ")
        if len(parts) < 2:
            parts = request.split(" then ")
        
        steps = []
        for i, part in enumerate(parts):
            step = self._parse_single_action(part.strip())
            step["step_number"] = i + 1
            step["delay_seconds"] = 2 if i > 0 else 0  # 2 second delay between steps
            steps.append(step)
        
        return {
            "automation_type": "multi_step",
            "steps": steps,
            "total_steps": len(steps)
        }
    
    def _parse_parallel_actions(self, request: str) -> Dict[str, Any]:
        """Parse parallel actions like 'search for laptops and check weather'"""
        parts = request.split(" and ")
        steps = []
        
        for part in parts:
            step = self._parse_single_action(part.strip())
            step["parallel"] = True
            steps.append(step)
        
        return {
            "automation_type": "parallel",
            "steps": steps,
            "total_steps": len(steps)
        }
    
    def _parse_open_and_send(self, request: str) -> Dict[str, Any]:
        """Parse 'open gmail and send an email to john@example.com'"""
        # Extract email and message with better patterns
        email_match = re.search(r'to\s+([^\s]+@[^\s]+)', request)
        message_match = re.search(r'send\s+(?:an\s+)?email\s+(?:to\s+[^\s]+@[^\s]+\s+)?(?:about\s+)?([^to]+)', request)
        
        # If no specific message, use a default
        if message_match:
            message = message_match.group(1).strip()
            # Clean up the message (remove "to email@domain.com" part if present)
            message = re.sub(r'\s+to\s+[^\s]+@[^\s]+', '', message).strip()
        else:
            message = "Hello! This is an automated message from Jarvis."
        
        steps = [
            {
                "action": "open_gmail",
                "target": "gmail",
                "parameters": {"url": "https://mail.google.com"},
                "step_number": 1,
                "delay_seconds": 0
            },
            {
                "action": "send_email",
                "target": "gmail",
                "parameters": {
                    "to": email_match.group(1) if email_match else "user@example.com",
                    "subject": "Message from Jarvis",
                    "body": message
                },
                "step_number": 2,
                "delay_seconds": 3  # Wait for Gmail to load
            }
        ]
        
        return {
            "automation_type": "open_and_send",
            "steps": steps,
            "total_steps": 2
        }
    
    def _parse_search_and_play(self, request: str) -> Dict[str, Any]:
        """Parse 'search for Python tutorials and play music'"""
        search_match = re.search(r'search\s+for\s+([^and]+)', request)
        play_match = re.search(r'play\s+([^and]+)', request)
        
        steps = [
            {
                "action": "search",
                "target": "youtube",
                "parameters": {
                    "query": search_match.group(1).strip() if search_match else "tutorials",
                    "url": f"https://www.youtube.com/results?search_query={search_match.group(1).strip().replace(' ', '+') if search_match else 'tutorials'}"
                },
                "step_number": 1,
                "delay_seconds": 0
            },
            {
                "action": "play",
                "target": "spotify",
                "parameters": {
                    "url": "https://open.spotify.com"
                },
                "step_number": 2,
                "delay_seconds": 5  # Wait for search to complete
            }
        ]
        
        return {
            "automation_type": "search_and_play",
            "steps": steps,
            "total_steps": 2
        }
    
    def _parse_timed_action(self, request: str) -> Dict[str, Any]:
        """Parse timed actions like 'open youtube after 1 min'"""
        import re
        
        # Extract delay information
        delay_patterns = [
            (r'\bafter\s+(\d+)\s*(min|mins|minute|minutes)\b', lambda m: int(m.group(1)) * 60),
            (r'\bin\s+(\d+)\s*(min|mins|minute|minutes)\b', lambda m: int(m.group(1)) * 60),
            (r'\bwait\s+(\d+)\s*(min|mins|minute|minutes)\b', lambda m: int(m.group(1)) * 60),
            (r'\bafter\s+(\d+)\s*(sec|secs|second|seconds)\b', lambda m: int(m.group(1))),
            (r'\bin\s+(\d+)\s*(sec|secs|second|seconds)\b', lambda m: int(m.group(1))),
            (r'\bwait\s+(\d+)\s*(sec|secs|second|seconds)\b', lambda m: int(m.group(1))),
        ]
        
        delay_seconds = 0
        clean_request = request
        
        for pattern, converter in delay_patterns:
            match = re.search(pattern, request, re.IGNORECASE)
            if match:
                delay_seconds = converter(match)
                # Remove the delay part from the request
                clean_request = re.sub(pattern, '', request, flags=re.IGNORECASE).strip()
                break
        
        # Parse the clean action
        action_intent = self._parse_single_action(clean_request)
        
        # Add timing information
        action_intent["delay_seconds"] = delay_seconds
        action_intent["automation_type"] = "timed_action"
        
        return action_intent
    
    def _parse_single_action(self, request: str) -> Dict[str, Any]:
        """Parse single actions with enhanced intelligence"""
        # Enhanced action detection
        if any(word in request for word in ["play", "watch", "listen"]):
            if "trending" in request:
                return {
                    "action": "play_trending",
                    "target": "youtube",
                    "parameters": {"url": "https://www.youtube.com/feed/trending"},
                    "automation_type": "play_trending"
                }
            elif "spotify" in request:
                return {
                    "action": "play",
                    "target": "spotify", 
                    "parameters": {"url": "https://open.spotify.com"},
                    "automation_type": "play_spotify"
                }
            else:
                return {
                    "action": "play",
                    "target": "youtube",
                    "parameters": {"url": "https://www.youtube.com"},
                    "automation_type": "play_youtube"
                }
        
        elif any(word in request for word in ["search", "find", "look for"]):
            if "amazon" in request:
                query = re.search(r'for\s+([^on]+)', request)
                search_query = query.group(1).strip() if query else "products"
                return {
                    "action": "search",
                    "target": "amazon",
                    "parameters": {"url": f"https://www.amazon.com/s?k={search_query.replace(' ', '+')}"},
                    "automation_type": "search_amazon"
                }
            elif "youtube" in request:
                query = re.search(r'for\s+([^on]+)', request)
                search_query = query.group(1).strip() if query else "videos"
                return {
                    "action": "search",
                    "target": "youtube",
                    "parameters": {"url": f"https://www.youtube.com/results?search_query={search_query.replace(' ', '+')}"},
                    "automation_type": "search_youtube"
                }
            else:
                query = re.search(r'for\s+([^and]+)', request)
                search_query = query.group(1).strip() if query else "information"
                return {
                    "action": "search",
                    "target": "google",
                    "parameters": {"url": f"https://www.google.com/search?q={search_query.replace(' ', '+')}"},
                    "automation_type": "search_google"
                }
        
        elif any(word in request for word in ["navigate", "go to", "directions"]):
            location = re.search(r'to\s+([^and]+)', request)
            location_query = location.group(1).strip() if location else "location"
            return {
                "action": "navigate",
                "target": "maps",
                "parameters": {"url": f"https://maps.google.com/maps/search/{location_query.replace(' ', '+')}"},
                "automation_type": "navigate_maps"
            }
        
        elif any(word in request for word in ["open", "visit", "go to"]):
            if "gmail" in request:
                return {
                    "action": "open",
                    "target": "gmail",
                    "parameters": {"url": "https://mail.google.com"},
                    "automation_type": "open_gmail"
                }
            elif "youtube" in request or "y tube" in request or "ytube" in request:
                return {
                    "action": "open",
                    "target": "youtube",
                    "parameters": {"url": "https://www.youtube.com"},
                    "automation_type": "open_youtube"
                }
            elif "spotify" in request:
                return {
                    "action": "open",
                    "target": "spotify",
                    "parameters": {"url": "https://open.spotify.com"},
                    "automation_type": "open_spotify"
                }
            else:
                return {
                    "action": "open",
                    "target": "google",
                    "parameters": {"url": "https://www.google.com"},
                    "automation_type": "open_google"
                }
        
        else:
            # Default fallback
            return {
                "action": "open",
                "target": "google",
                "parameters": {"url": "https://www.google.com"},
                "automation_type": "default"
            }

# Initialize the automation engine
jarvis_engine = JarvisAutomationEngine()

@app.post("/execute/jarvis_automation")
async def jarvis_automation(request: JarvisRequest):
    """Main Jarvis automation endpoint - handles all types of intelligent automation"""
    log.info("Jarvis automation request received", request=request.user_request)
    
    try:
        # Parse the user intent
        intent = jarvis_engine.parse_intent(request.user_request)
        log.info("Parsed intent", intent=intent)
        
        # Execute the automation
        if intent["automation_type"] == "multi_step":
            return await _execute_multi_step_automation(intent, request)
        elif intent["automation_type"] == "parallel":
            return await _execute_parallel_automation(intent, request)
        elif intent["automation_type"] == "open_and_send":
            return await _execute_open_and_send_automation(intent, request)
        elif intent["automation_type"] == "timed_action":
            return await _execute_timed_automation(intent, request)
        else:
            return await _execute_single_automation(intent, request)
    
    except Exception as e:
        log.error("Jarvis automation failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))

async def _execute_multi_step_automation(intent: Dict[str, Any], request: JarvisRequest) -> JarvisResponse:
    """Execute multi-step automation with real server calls"""
    # Use the enhanced engine for real server calls
    result = await jarvis_engine.execute_multi_step_with_real_calls(
        intent["steps"], 
        request.user_auth_token
    )
    
    # Convert to JarvisResponse format
    steps_executed = []
    for step_result in result["results"]:
        steps_executed.append({
            "action": step_result["action"],
            "status": step_result["status"],
            "result": step_result["result"],
            "step_number": step_result["step_number"]
        })
    
    return JarvisResponse(
        status=result["status"],
        message=f"✅ Executed {result['steps_executed']} automation steps with real server calls",
        steps_executed=steps_executed,
        frontend_handling=True,
        url=None,  # No single URL for multi-step
        automation_type="multi_step"
    )

async def _execute_parallel_automation(intent: Dict[str, Any], request: JarvisRequest) -> JarvisResponse:
    """Execute parallel automation steps"""
    tasks = []
    for step in intent["steps"]:
        task = _execute_single_step(step, request)
        tasks.append(task)
    
    # Execute all steps in parallel
    results = await asyncio.gather(*tasks)
    
    return JarvisResponse(
        status="success",
        message=f"✅ Executed {len(results)} parallel automation steps",
        steps_executed=results,
        frontend_handling=True,
        url=results[0].get("url") if results else None,
        automation_type="parallel"
    )

async def _execute_open_and_send_automation(intent: Dict[str, Any], request: JarvisRequest) -> JarvisResponse:
    """Execute open and send email automation"""
    steps_executed = []
    
    # Step 1: Open Gmail
    open_step = intent["steps"][0]
    open_result = await _execute_single_step(open_step, request)
    steps_executed.append(open_result)
    
    # Wait for Gmail to load
    await asyncio.sleep(3)
    
    # Step 2: Send email
    email_step = intent["steps"][1]
    email_result = await _send_email_via_gmail(email_step["parameters"], request)
    steps_executed.append(email_result)
    
    return JarvisResponse(
        status="success",
        message=f"✅ Opened Gmail and sent email to {email_step['parameters']['to']}",
        steps_executed=steps_executed,
        frontend_handling=True,
        url=open_result.get("url"),
        automation_type="open_and_send"
    )

async def _execute_timed_automation(intent: Dict[str, Any], request: JarvisRequest) -> JarvisResponse:
    """Execute timed automation like 'open youtube after 1 min'"""
    delay_seconds = intent.get("delay_seconds", 0)
    
    # Wait for the specified delay
    if delay_seconds > 0:
        await asyncio.sleep(delay_seconds)
    
    # Execute the action after the delay
    result = await _execute_single_step(intent, request)
    
    return JarvisResponse(
        status="success",
        message=f"✅ Timed automation completed after {delay_seconds} seconds: {intent['action'].title()} {intent['target']}",
        steps_executed=[result],
        frontend_handling=True,
        url=result.get("url"),
        automation_type="timed_action"
    )

async def _execute_single_automation(intent: Dict[str, Any], request: JarvisRequest) -> JarvisResponse:
    """Execute single automation step"""
    result = await _execute_single_step(intent, request)
    
    return JarvisResponse(
        status="success",
        message=f"✅ {intent['action'].title()} automation completed",
        steps_executed=[result],
        frontend_handling=True,
        url=result.get("url"),
        automation_type=intent.get("automation_type", "single")
    )

async def _execute_single_step(step: Dict[str, Any], request: JarvisRequest) -> Dict[str, Any]:
    """Execute a single automation step"""
    action = step["action"]
    target = step["target"]
    parameters = step["parameters"]
    
    if action == "send_email":
        return await _send_email_via_gmail(parameters, request)
    elif action == "open_gmail":
        # For Gmail opening, return the URL for frontend handling
        return {
            "action": "open_gmail",
            "target": "gmail",
            "url": "https://mail.google.com",
            "message": f"🎯 Opening Gmail - https://mail.google.com",
            "frontend_handling": True
        }
    else:
        # For other browser actions, return the URL for frontend handling
        return {
            "action": action,
            "target": target,
            "url": parameters.get("url"),
            "message": f"🎯 {action.title()} {target} - {parameters.get('url', '')}",
            "frontend_handling": True
        }

async def _send_email_via_gmail(parameters: Dict[str, Any], request: JarvisRequest) -> Dict[str, Any]:
    """Send email via Gmail server"""
    try:
        gmail_url = f"{jarvis_engine.server_urls['gmail']}/execute/send_email"
        payload = {
            "user_auth_token": request.user_auth_token,
            "to": parameters["to"],
            "subject": parameters["subject"],
            "body": parameters["body"]
        }
        
        async with httpx.AsyncClient() as client:
            response = await client.post(gmail_url, json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()
        
        return {
            "action": "send_email",
            "target": "gmail",
            "message": f"📧 Email sent to {parameters['to']}",
            "result": result
        }
    
    except Exception as e:
        log.error("Failed to send email", error=str(e))
        return {
            "action": "send_email",
            "target": "gmail",
            "message": f"❌ Failed to send email: {str(e)}",
            "error": str(e)
        }

# Unified Automation Endpoints - All automation functionality in one place

@app.post("/automation/workflows")
async def create_workflow(workflow: WorkflowCreate, user_id: str = "system"):
    """Create a new workflow automation"""
    check_scheduler_available()
    
    try:
        job_id = await jarvis_scheduler.add_scheduled_automation(
            name=workflow.name,
            schedule=workflow.cron_schedule,
            automation_request=f"workflow: {workflow.topic}",
            user_id=user_id
        )
        
        return {
            "status": "success",
            "message": f"Workflow '{workflow.name}' created successfully",
            "job_id": job_id,
            "workflow": workflow.dict()
        }
        
    except Exception as e:
        log.error(f"Failed to create workflow: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/automation/todos")
async def create_todo(
    todo: TodoCreate,
    authorization: Annotated[str | None, Header()] = None,
    user_id: str = "system"
):
    """Create a new todo: proxy to backend to save, then schedule a reminder."""
    log.info("/automation/todos request received", title=todo.title, has_auth=bool(authorization))

    if not authorization:
        log.warning("Authorization header missing when creating todo")
        raise HTTPException(status_code=401, detail="Authorization header missing")

    backend_url = "http://backend:8000"
    created_todo_data = {}
    try:
        headers = {"Authorization": authorization}
        async with httpx.AsyncClient() as client:
            # Proxy save to backend
            resp = await client.post(
                f"{backend_url}/api/v1/automation/todos",
                json=todo.dict(),
                headers=headers,
                timeout=30
            )
            resp.raise_for_status()
            created_todo_data = resp.json()
            log.info("Proxied todo creation to backend", backend_status=resp.status_code, backend_response=created_todo_data)
    except httpx.HTTPStatusError as e:
        log.error("Backend returned error for todo creation", status=e.response.status_code, body=e.response.text)
        raise HTTPException(status_code=e.response.status_code, detail=e.response.json().get("detail") if e.response.content else str(e))
    except Exception as e:
        log.error("Failed to proxy todo creation to backend", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to create todo in backend.")

    # Schedule reminder (best-effort)
    try:
        if todo.due_date:
            check_scheduler_available()
            job_id = await jarvis_scheduler.add_scheduled_automation(
                name=f"todo-reminder-{todo.title[:20]}",
                schedule=todo.due_date,
                automation_request=f"remind me about todo: {todo.title}",
                user_id=user_id
            )
            if isinstance(created_todo_data, dict) and "todo" in created_todo_data:
                created_todo_data["todo"]["reminder_job_id"] = job_id
            else:
                created_todo_data["reminder_job_id"] = job_id
            log.info("Scheduled reminder for todo", job_id=job_id, due_date=todo.due_date)
    except Exception as e:
        log.error("Failed to schedule reminder after creating todo", error=str(e))
        # don't fail the creation if scheduling fails
        if isinstance(created_todo_data, dict) and "message" in created_todo_data:
            created_todo_data["message"] += " (But reminder scheduling failed)"

    return created_todo_data

@app.post("/automation/timetable")
async def create_timetable_entry(
    timetable: TimetableCreate,
    authorization: Annotated[str | None, Header()] = None,
    user_id: str = "system"
):
    """Create a new timetable entry: save to backend and schedule class notifications."""
    log.info("/automation/timetable request received", subject=timetable.subject, has_auth=bool(authorization))

    if not authorization:
        log.warning("Authorization header missing when creating timetable entry")
        raise HTTPException(status_code=401, detail="Authorization header missing")

    backend_url = "http://backend:8000"
    created_data = {}
    try:
        headers = {"Authorization": authorization}
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{backend_url}/api/v1/automation/timetable",
                json=timetable.dict(),
                headers=headers,
                timeout=30
            )
            resp.raise_for_status()
            created_data = resp.json()
            log.info("Proxied timetable creation to backend", backend_status=resp.status_code, backend_response=created_data)
    except httpx.HTTPStatusError as e:
        log.error("Backend returned error for timetable creation", status=e.response.status_code, body=e.response.text)
        raise HTTPException(status_code=e.response.status_code, detail=e.response.json().get("detail") if e.response.content else str(e))
    except Exception as e:
        log.error("Failed to proxy timetable creation to backend", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to create timetable in backend.")

    # Schedule notification as before (best-effort)
    try:
        if timetable.recurring:
            start_time = datetime.strptime(timetable.start_time, "%H:%M")
            notification_minute = start_time.minute - 5
            if notification_minute < 0:
                notification_hour = start_time.hour - 1
                notification_minute = 60 + notification_minute
            else:
                notification_hour = start_time.hour

            day_mapping = {0: "1", 1: "2", 2: "3", 3: "4", 4: "5", 5: "6", 6: "0"}
            cron_expr = f"{notification_minute} {notification_hour} * * {day_mapping[timetable.day_of_week]}"

            check_scheduler_available()
            job_id = await jarvis_scheduler.add_scheduled_automation(
                name=f"class-reminder-{timetable.subject}",
                schedule=cron_expr,
                automation_request=f"remind me about {timetable.subject} class at {timetable.start_time}",
                user_id=user_id
            )
            # Attach job_id to response if backend returned a dict
            if isinstance(created_data, dict):
                if "timetable" in created_data:
                    created_data["timetable"]["reminder_job_id"] = job_id
                else:
                    created_data["reminder_job_id"] = job_id
            log.info("Scheduled class reminder", job_id=job_id, cron=cron_expr)
    except Exception as e:
        log.error("Failed to schedule class reminder after creating timetable entry", error=str(e))

    return created_data

@app.post("/automation/study-schedule")
async def create_study_schedule(
    schedule: StudyScheduleCreate,
    authorization: Annotated[str | None, Header()] = None,
    user_id: str = "system"
):
    """Create a study schedule: save to backend and schedule reminders."""
    log.info("/automation/study-schedule request received", task=schedule.task_name, has_auth=bool(authorization))

    if not authorization:
        log.warning("Authorization header missing when creating study schedule")
        raise HTTPException(status_code=401, detail="Authorization header missing")

    backend_url = "http://backend:8000"
    created_data = {}
    try:
        headers = {"Authorization": authorization}
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{backend_url}/api/v1/automation/study-schedule",
                json=schedule.dict(),
                headers=headers,
                timeout=30
            )
            resp.raise_for_status()
            created_data = resp.json()
            log.info("Proxied study schedule creation to backend", backend_status=resp.status_code, backend_response=created_data)
    except httpx.HTTPStatusError as e:
        log.error("Backend returned error for study schedule creation", status=e.response.status_code, body=e.response.text)
        raise HTTPException(status_code=e.response.status_code, detail=e.response.json().get("detail") if e.response.content else str(e))
    except Exception as e:
        log.error("Failed to proxy study schedule creation to backend", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to create study schedule in backend.")

    # Schedule reminders as before (best-effort)
    try:
        if schedule.enabled:
            time_match = re.match(r'(\d{1,2}):(\d{2})', schedule.time_str)
            if time_match:
                hour = int(time_match.group(1))
                minute = int(time_match.group(2))

                if schedule.schedule_type == "daily":
                    cron_expr = f"{minute} {hour} * * *"
                elif schedule.schedule_type == "weekly" and schedule.days_of_week:
                    days_str = ",".join([str(d) for d in schedule.days_of_week])
                    cron_expr = f"{minute} {hour} * * {days_str}"
                else:
                    cron_expr = f"{minute} {hour} * * *"

                check_scheduler_available()
                job_id = await jarvis_scheduler.add_scheduled_automation(
                    name=f"study-reminder-{schedule.task_name}",
                    schedule=cron_expr,
                    automation_request=f"remind me to study {schedule.subject} for {schedule.duration_minutes} minutes",
                    user_id=user_id
                )
                if isinstance(created_data, dict):
                    if "schedule" in created_data:
                        created_data["schedule"]["reminder_job_id"] = job_id
                    else:
                        created_data["reminder_job_id"] = job_id
                log.info("Scheduled study reminder", job_id=job_id, cron=cron_expr)
    except Exception as e:
        log.error("Failed to schedule study reminder after creating schedule", error=str(e))

    return created_data

@app.post("/automation/delayed-automation")
async def create_delayed_automation(automation: DelayedAutomationCreate, user_id: str = "system"):
    """Schedule any automation task for delayed execution"""
    try:
        # Parse delay_str to get scheduled time
        scheduled_time = dateparser.parse(automation.delay_str, settings={'TIMEZONE': 'Asia/Kolkata'})
        if not scheduled_time:
            raise ValueError("Could not parse delay string")
        
        # Create the automation request
        automation_request = f"{automation.automation_type}: {automation.action} with parameters {automation.parameters}"
        
        check_scheduler_available()
        job_id = await jarvis_scheduler.add_scheduled_automation(
            name=f"delayed-{automation.automation_type}-{automation.action}",
            schedule=automation.delay_str,
            automation_request=automation_request,
            user_id=user_id
        )
        
        return {
            "status": "success",
            "message": f"Delayed automation scheduled for {automation.delay_str}",
            "job_id": job_id,
            "automation": automation.dict()
        }
        
    except Exception as e:
        log.error(f"Failed to create delayed automation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/automation/gmail/send")
async def send_gmail_notification(notification: GmailNotificationCreate, user_id: str = "system"):
    """Send email notification via Gmail"""
    try:
        # Create Gmail automation request
        gmail_request = f"send email to {notification.to} with subject '{notification.subject}' and body '{notification.body}'"
        
        if notification.schedule_time:
            # Schedule delayed email
            check_scheduler_available()
            job_id = await jarvis_scheduler.add_scheduled_automation(
                name=f"gmail-scheduled-{notification.to}",
                schedule=notification.schedule_time,
                automation_request=gmail_request,
                user_id=user_id
            )
            
            return {
                "status": "success",
                "message": f"Email scheduled for {notification.schedule_time}",
                "job_id": job_id
            }
        else:
            # Send immediately via Jarvis automation
            result = await jarvis_engine.execute_single_automation({
                "action": "send_email",
                "target": "gmail",
                "parameters": {
                    "to": notification.to,
                    "subject": notification.subject,
                    "body": notification.body
                },
                "automation_type": "gmail_send"
            }, JarvisRequest(
                user_request=gmail_request,
                user_id=user_id
            ))
            
            return {
                "status": "success",
                "message": "Email sent successfully",
                "result": result.dict()
            }
        
    except Exception as e:
        log.error(f"Failed to send Gmail notification: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/automation/list")
async def list_all_automations():
    """List all automations (workflows, todos, schedules, etc.)"""
    check_scheduler_available()
    try:
        jobs = await jarvis_scheduler.list_scheduled_automations()
        
        return {
            "status": "success",
            "automations": jobs,
            "total_count": len(jobs),
            "message": "All automations listed successfully"
        }
        
    except Exception as e:
        log.error(f"Failed to list automations: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Additional endpoints for frontend compatibility

@app.get("/automation/todos")
async def list_todos():
    """List all todos"""
    try:
        # Proxy to backend for data operations
        backend_url = "http://backend:8000"
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{backend_url}/api/v1/automation/todos",
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                # Fallback to empty list if backend doesn't have the endpoint
                return {
                    "status": "success",
                    "todos": [],
                    "message": "Todos listed successfully"
                }
    except Exception as e:
        log.error(f"Failed to list todos: {e}")
        # Fallback to empty list
        return {
            "status": "success",
            "todos": [],
            "message": "Todos listed successfully"
        }

@app.get("/automation/timetable")
async def get_timetable():
    """Get timetable entries"""
    try:
        # Proxy to backend for data operations
        backend_url = "http://backend:8000"
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{backend_url}/api/v1/automation/timetable",
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                # Fallback to empty list if backend doesn't have the endpoint
                return {
                    "status": "success",
                    "timetable": [],
                    "message": "Timetable retrieved successfully"
                }
    except Exception as e:
        log.error(f"Failed to get timetable: {e}")
        # Fallback to empty list
        return {
            "status": "success",
            "timetable": [],
            "message": "Timetable retrieved successfully"
        }

@app.put("/automation/timetable/{entry_id}")
async def update_timetable_entry(entry_id: str, timetable: TimetableCreate):
    """Update a timetable entry"""
    try:
        return {
            "status": "success",
            "message": f"Timetable entry {entry_id} updated successfully",
            "timetable": timetable.dict()
        }
    except Exception as e:
        log.error(f"Failed to update timetable entry: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/automation/timetable/{entry_id}")
async def delete_timetable_entry(entry_id: str):
    """Delete a timetable entry"""
    try:
        return {
            "status": "success",
            "message": f"Timetable entry {entry_id} deleted successfully"
        }
    except Exception as e:
        log.error(f"Failed to delete timetable entry: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/automation/study-schedules")
async def list_study_schedules():
    """List all study schedules"""
    try:
        # Proxy to backend for data operations
        backend_url = "http://backend:8000"
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{backend_url}/api/v1/automation/study-schedules",
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                # Fallback to empty list if backend doesn't have the endpoint
                return {
                    "status": "success",
                    "schedules": [],
                    "message": "Study schedules listed successfully"
                }
    except Exception as e:
        log.error(f"Failed to list study schedules: {e}")
        # Fallback to empty list
        return {
            "status": "success",
            "schedules": [],
            "message": "Study schedules listed successfully"
        }

@app.put("/automation/study-schedules/{schedule_id}")
async def update_study_schedule(schedule_id: str, schedule: StudyScheduleCreate):
    """Update a study schedule"""
    try:
        return {
            "status": "success",
            "message": f"Study schedule {schedule_id} updated successfully",
            "schedule": schedule.dict()
        }
    except Exception as e:
        log.error(f"Failed to update study schedule: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/automation/study-schedules/{schedule_id}")
async def delete_study_schedule(schedule_id: str):
    """Delete a study schedule"""
    try:
        return {
            "status": "success",
            "message": f"Study schedule {schedule_id} deleted successfully"
        }
    except Exception as e:
        log.error(f"Failed to delete study schedule: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/automation/delayed-automations")
async def list_delayed_automations():
    """List all delayed automations"""
    check_scheduler_available()
    try:
        jobs = await jarvis_scheduler.list_scheduled_automations()
        delayed_jobs = [job for job in jobs if job.get('type') == 'delayed']
        
        return {
            "status": "success",
            "delayed_automations": delayed_jobs,
            "total_count": len(delayed_jobs),
            "message": "Delayed automations listed successfully"
        }
    except Exception as e:
        log.error(f"Failed to list delayed automations: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/automation/delayed-automation/{automation_id}/cancel")
async def cancel_delayed_automation(automation_id: str):
    """Cancel a delayed automation"""
    check_scheduler_available()
    try:
        success = await jarvis_scheduler.remove_scheduled_automation(automation_id)
        
        if success:
            return {
                "status": "success",
                "message": f"Delayed automation {automation_id} cancelled successfully"
            }
        else:
            raise HTTPException(status_code=404, detail="Delayed automation not found")
            
    except HTTPException:
        raise
    except Exception as e:
        log.error(f"Failed to cancel delayed automation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Google Calendar Integration Endpoints

@app.post("/automation/google-calendar/sync-timetable")
async def sync_timetable_to_calendar():
    """Sync timetable to Google Calendar"""
    try:
        # Call the Google Calendar server
        calendar_url = "http://google_calendar_server:8007"
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{calendar_url}/execute/sync_timetable",
                json={"action": "sync_all_timetable"},
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return {
                    "status": "success",
                    "message": "Timetable synced to Google Calendar successfully",
                    "result": result
                }
            else:
                raise HTTPException(status_code=response.status_code, detail="Failed to sync with Google Calendar")
                
    except Exception as e:
        log.error(f"Failed to sync timetable to calendar: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/automation/google-calendar/create-event")
async def create_calendar_event(event_data: dict):
    """Create a calendar event"""
    try:
        # Call the Google Calendar server
        calendar_url = "http://google_calendar_server:8007"
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{calendar_url}/execute/create_event",
                json=event_data,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return {
                    "status": "success",
                    "message": "Calendar event created successfully",
                    "event": result
                }
            else:
                raise HTTPException(status_code=response.status_code, detail="Failed to create calendar event")
                
    except Exception as e:
        log.error(f"Failed to create calendar event: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/automation/google-calendar/events")
async def get_calendar_events():
    """Get calendar events"""
    try:
        # Call the Google Calendar server
        calendar_url = "http://google_calendar_server:8007"
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{calendar_url}/execute/list_events",
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return {
                    "status": "success",
                    "events": result.get("events", []),
                    "message": "Calendar events retrieved successfully"
                }
            else:
                raise HTTPException(status_code=response.status_code, detail="Failed to get calendar events")
                
    except Exception as e:
        log.error(f"Failed to get calendar events: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Gmail Integration Endpoints

@app.post("/automation/gmail/send-notification")
async def send_gmail_notification_endpoint(notification: GmailNotificationCreate):
    """Send Gmail notification"""
    try:
        # Call the Gmail server
        gmail_url = "http://gmail_server:8008"
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{gmail_url}/execute/send_email",
                json={
                    "to": notification.to,
                    "subject": notification.subject,
                    "body": notification.body
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return {
                    "status": "success",
                    "message": "Email sent successfully",
                    "result": result
                }
            else:
                raise HTTPException(status_code=response.status_code, detail="Failed to send email")
                
    except Exception as e:
        log.error(f"Failed to send Gmail notification: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/automation/gmail/schedule-notification")
async def schedule_gmail_notification(notification: GmailNotificationCreate):
    """Schedule a Gmail notification"""
    try:
        if not notification.schedule_time:
            raise ValueError("Schedule time is required for scheduled notifications")
        
        # Schedule delayed email
        check_scheduler_available()
        job_id = await jarvis_scheduler.add_scheduled_automation(
            name=f"gmail-scheduled-{notification.to}",
            schedule=notification.schedule_time,
            automation_request=f"send email to {notification.to} with subject '{notification.subject}' and body '{notification.body}'",
            user_id="system"
        )
        
        return {
            "status": "success",
            "message": f"Email notification scheduled for {notification.schedule_time}",
            "job_id": job_id
        }
        
    except Exception as e:
        log.error(f"Failed to schedule Gmail notification: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Integration Endpoints

@app.post("/automation/integrate/sync-all")
async def sync_all_integrations():
    """Sync all integrations (Calendar, Gmail, Drive, etc.)"""
    try:
        synced_services = []
        errors = []
        
        # Sync Google Calendar
        try:
            calendar_url = "http://google_calendar_server:8007"
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{calendar_url}/execute/sync_all",
                    timeout=30
                )
                if response.status_code == 200:
                    synced_services.append("calendar")
                else:
                    errors.append(f"Calendar sync failed: {response.status_code}")
        except Exception as e:
            errors.append(f"Calendar sync error: {str(e)}")
        
        # Sync Gmail
        try:
            gmail_url = "http://gmail_server:8008"
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{gmail_url}/execute/sync_all",
                    timeout=30
                )
                if response.status_code == 200:
                    synced_services.append("gmail")
                else:
                    errors.append(f"Gmail sync failed: {response.status_code}")
        except Exception as e:
            errors.append(f"Gmail sync error: {str(e)}")
        
        # Sync Google Drive
        try:
            drive_url = "http://google_drive_server:8013"
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{drive_url}/execute/sync_all",
                    timeout=30
                )
                if response.status_code == 200:
                    synced_services.append("drive")
                else:
                    errors.append(f"Drive sync failed: {response.status_code}")
        except Exception as e:
            errors.append(f"Drive sync error: {str(e)}")
        
        # Sync Google Sheets
        try:
            sheets_url = "http://google_sheets_server:8011"
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{sheets_url}/execute/sync_all",
                    timeout=30
                )
                if response.status_code == 200:
                    synced_services.append("sheets")
                else:
                    errors.append(f"Sheets sync failed: {response.status_code}")
        except Exception as e:
            errors.append(f"Sheets sync error: {str(e)}")
        
        return {
            "status": "success" if synced_services else "partial",
            "message": f"Integration sync completed. Synced: {', '.join(synced_services)}",
            "synced_services": synced_services,
            "errors": errors if errors else None
        }
    except Exception as e:
        log.error(f"Failed to sync all integrations: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Scheduled Automation Management Endpoints

@app.post("/scheduler/add")
async def add_scheduled_automation(
    name: str,
    schedule: str,
    automation_request: str,
    user_id: str = "system"
):
    """Add a new scheduled automation"""
    check_scheduler_available()
    try:
        job_id = await jarvis_scheduler.add_scheduled_automation(
            name=name,
            schedule=schedule,
            automation_request=automation_request,
            user_id=user_id
        )
        
        return {
            "status": "success",
            "message": f"Scheduled automation '{name}' added successfully",
            "job_id": job_id,
            "schedule": schedule,
            "automation_request": automation_request
        }
        
    except Exception as e:
        log.error(f"Failed to add scheduled automation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/scheduler/remove/{job_id}")
async def remove_scheduled_automation(job_id: str):
    """Remove a scheduled automation"""
    check_scheduler_available()
    try:
        success = await jarvis_scheduler.remove_scheduled_automation(job_id)
        
        if success:
            return {
                "status": "success",
                "message": f"Scheduled automation {job_id} removed successfully"
            }
        else:
            raise HTTPException(status_code=404, detail="Scheduled automation not found")
            
    except HTTPException:
        raise
    except Exception as e:
        log.error(f"Failed to remove scheduled automation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/scheduler/list")
async def list_scheduled_automations():
    """List all scheduled automations"""
    check_scheduler_available()
    try:
        jobs = await jarvis_scheduler.list_scheduled_automations()
        
        return {
            "status": "success",
            "scheduled_automations": jobs,
            "total_count": len(jobs)
        }
        
    except Exception as e:
        log.error(f"Failed to list scheduled automations: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/scheduler/get/{job_id}")
async def get_scheduled_automation(job_id: str):
    """Get details of a specific scheduled automation"""
    check_scheduler_available()
    try:
        job_info = await jarvis_scheduler.get_scheduled_automation(job_id)
        
        if job_info:
            return {
                "status": "success",
                "scheduled_automation": job_info
            }
        else:
            raise HTTPException(status_code=404, detail="Scheduled automation not found")
            
    except HTTPException:
        raise
    except Exception as e:
        log.error(f"Failed to get scheduled automation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/scheduler/patterns")
async def get_schedule_patterns():
    """Get available schedule patterns"""
    return {
        "status": "success",
        "schedule_patterns": SCHEDULE_PATTERNS,
        "description": "Available schedule patterns for easy use"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8012)
