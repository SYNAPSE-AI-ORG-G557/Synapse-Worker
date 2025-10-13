# src/tasks/agentic_tasks.py
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Final, Optional, Tuple, Union

import structlog
from pydantic import BaseModel, ValidationError, field_validator
from typing_extensions import Literal

# --- Keep your original import shape for compatibility ---
from src.worker import app, ResilientTask              # For @app.task decorator
from src.services.main_service import ml_service_context
from src.worker import app as celery_app               # For send_task
from src.tasks.loop import run as _run
from src.services.real.llm_service import get_llm_service
import httpx
from pydantic import BaseModel

log = structlog.get_logger(__name__)

# =========================
# Calendar Function Calling Models
# =========================

class CalendarEventData(BaseModel):
    """Structured calendar event data extracted via LLM function calling"""
    summary: str
    start_time: str  # Natural language or ISO format
    duration_hours: float = 1.0
    description: str = ""
    all_day: bool = False

# =========================
# Constants & Type Helpers
# =========================

AllowedRoute = Literal[
    "store_info", "retrieve_info", "answer_directly", "web_search",
    "set_reminder", "calendar_event", "file_operation", "shell_command",
    "automation_subscription", "gmail_send", "weather", "browser_automation",
    "multi_step_automation", "jarvis_automation"
]

class Route(str, Enum):
    STORE = "store_info"
    RETRIEVE = "retrieve_info"
    ANSWER = "answer_directly"
    WEB_SEARCH = "web_search"
    REMINDER = "set_reminder"
    CALENDAR = "calendar_event"
    FILE_OP = "file_operation"
    SHELL = "shell_command"
    AUTOMATION = "automation_subscription"
    GMAIL = "gmail_send"
    WEATHER = "weather"
    BROWSER = "browser_automation"
    MULTI_STEP = "multi_step_automation"
    JARVIS = "jarvis_automation"


@dataclass(frozen=True)
class RouteTarget:
    task_name: str
    queue: str


ROUTE_TABLE: Final[Dict[Route, RouteTarget]] = {
    Route.STORE:      RouteTarget(task_name="save_memory_task",  queue="gpu"),  # Needs ML services
    Route.RETRIEVE:   RouteTarget(task_name="find_memory_task",  queue="gpu"),
    Route.ANSWER:     RouteTarget(task_name="direct_llm_task",   queue="cpu_light"),  # Needs LLM service
    Route.WEB_SEARCH: RouteTarget(task_name="web_search_task",   queue="cpu_light"),
    Route.REMINDER:   RouteTarget(task_name="reminder_task",     queue="cpu_light"),
    Route.CALENDAR:   RouteTarget(task_name="calendar_task",     queue="cpu_light"),
    Route.FILE_OP:    RouteTarget(task_name="file_operation_task", queue="cpu_light"),
    Route.SHELL:      RouteTarget(task_name="shell_command_task", queue="cpu_light"),
    Route.AUTOMATION: RouteTarget(task_name="automation_task",   queue="cpu_light"),
    Route.GMAIL:      RouteTarget(task_name="gmail_task",        queue="cpu_light"),
    Route.WEATHER:    RouteTarget(task_name="weather_task",      queue="cpu_light"),
    Route.BROWSER:    RouteTarget(task_name="browser_automation_task", queue="cpu_light"),
    Route.MULTI_STEP: RouteTarget(task_name="multi_step_automation_task", queue="cpu_light"),
    Route.JARVIS:     RouteTarget(task_name="jarvis_automation_task", queue="cpu_light"),
}

# =========================
# Heuristic Patterns
# =========================
# These are tuned to catch the common retrieval/store phrasings deterministically.

# Retrieval cues (questions about previously saved info)
RETRIEVE_PATTERNS: Final[Tuple[re.Pattern, ...]] = tuple([
    re.compile(r"\bwhat\s+did\s+i\s+(tell|say|ask)\s+you\b", re.I),
    re.compile(r"\b(do|did)\s+you\s+remember\s+(what|that)\b", re.I),
    re.compile(r"\bwho\s+did\s+i\s+say\b", re.I),
    re.compile(r"\bwhat\s+was\s+my\b", re.I),
    re.compile(r"\bwhat\s+is\s+my\b", re.I),  # e.g., "what is my favorite color?"
    re.compile(r"\bfrom\s+(earlier|before|previously)\b", re.I),
    re.compile(r"\b(as|like)\s+i\s+(said|told)\s+(earlier|before)\b", re.I),
    re.compile(r"\bwhat\s+did\s+i\s+ask\s+you\s+to\s+call\s+me\b", re.I),
])

# Store cues (imperatives telling the assistant to save/remember something)
STORE_PATTERNS: Final[Tuple[re.Pattern, ...]] = tuple([
    re.compile(r"\b(remember|save|store|note|keep)\b\s+(that|this)\b", re.I),
    re.compile(r"\b(add|put)\s+(this|that)\s+to\s+(memory|notes?)\b", re.I),
    re.compile(r"\bplease\s+(remember|save|store)\b", re.I),
])

# DISABLED: Manual patterns replaced with AI-powered intent detection
# WEB_SEARCH_PATTERNS: Final[Tuple[re.Pattern, ...]] = tuple([
#     re.compile(r"\bsearch\s+(?:the\s+)?web\b", re.I),
#     re.compile(r"\bsearch\s+(?:for\s+)?(?:the\s+)?(?:latest|current|recent)\b", re.I),
#     re.compile(r"\b(?:latest|current|recent|newest)\s+(?:news|information|updates?)\b", re.I),
#     re.compile(r"\bwhat\s+(?:is|are)\s+(?:the\s+)?(?:latest|current|recent)\b", re.I),
#     re.compile(r"\b(?:find|get|look\s+up)\s+(?:the\s+)?(?:latest|current|recent)\b", re.I),
#     re.compile(r"\b(?:google|search)\s+(?:for\s+)?(?:the\s+)?(?:latest|current|recent)\b", re.I),
#     re.compile(r"\b(?:web|internet|online)\s+search\b", re.I),
#     re.compile(r"\bsearch\s+(?:the\s+)?internet\b", re.I),
#     re.compile(r"\b(?:check|look)\s+(?:the\s+)?(?:web|internet|online)\b", re.I),
# ])

# # Reminder cues (requests to set reminders, alarms, etc.)
# REMINDER_PATTERNS: Final[Tuple[re.Pattern, ...]] = tuple([
#     re.compile(r"\bremind\s+me\b", re.I),
#     re.compile(r"\bset\s+(?:a\s+)?reminder\b", re.I),
#     re.compile(r"\b(?:alarm|alert)\s+me\b", re.I),
#     re.compile(r"\bnotify\s+me\b", re.I),
#     re.compile(r"\b(?:in|after)\s+\d+\s+(?:minute|hour|day|week)s?\b", re.I),
#     re.compile(r"\b(?:at|on)\s+\d+:\d+\b", re.I),
#     re.compile(r"\btomorrow\s+(?:at|@)\b", re.I),
#     re.compile(r"\b(?:play|start|begin)\s+.*\s+(?:in|after)\s+\d+\s+(?:minute|hour)s?\b", re.I),
# ])

# # Calendar cues (requests to schedule events, meetings, etc.)
# CALENDAR_PATTERNS: Final[Tuple[re.Pattern, ...]] = tuple([
#     re.compile(r"\bschedule\s+(?:an\s+)?(?:event|meeting|appointment)\b", re.I),
#     re.compile(r"\bcreate\s+(?:an\s+)?(?:event|meeting|appointment)\b", re.I),
#     re.compile(r"\badd\s+(?:an\s+)?(?:event|meeting|appointment)\b", re.I),
#     re.compile(r"\b(?:book|reserve)\s+(?:a\s+)?(?:time|slot)\b", re.I),
#     re.compile(r"\b(?:tomorrow|today|next\s+week)\s+(?:at|@)\b", re.I),
#     re.compile(r"\b(?:call|meeting|sync|standup|review)\s+(?:for|at)\b", re.I),
#     re.compile(r"\b(?:i\s+have\s+a\s+)?(?:meeting|appointment|call)\s+(?:tomorrow|today|next\s+week)\b", re.I),
#     re.compile(r"\b(?:remind\s+me\s+to\s+)?(?:call|meet|sync)\s+(?:with|at)\b", re.I),
#     re.compile(r"\b(?:calendar|google\s+calendar)\s+(?:event|meeting)\b", re.I),
#     re.compile(r"\b(?:set\s+up|arrange)\s+(?:a\s+)?(?:meeting|call|appointment)\b", re.I),
# ])

# # File operation cues (requests to read, write, create files)
# FILE_OP_PATTERNS: Final[Tuple[re.Pattern, ...]] = tuple([
#     re.compile(r"\b(?:write|create)\s+(?:a\s+)?file\b", re.I),
#     re.compile(r"\bread\s+(?:the\s+)?(?:file|content)\b", re.I),
#     re.compile(r"\b(?:save|store)\s+(?:to\s+)?(?:a\s+)?file\b", re.I),
#     re.compile(r"\b(?:open|view)\s+(?:the\s+)?file\b", re.I),
#     re.compile(r"\b(?:edit|modify)\s+(?:the\s+)?file\b", re.I),
#     re.compile(r"\b(?:\.txt|\.md|\.json|\.csv)\b", re.I),
# ])

# # Shell command cues (requests to run terminal commands)
# SHELL_PATTERNS: Final[Tuple[re.Pattern, ...]] = tuple([
#     re.compile(r"\b(?:run|execute)\s+(?:the\s+)?(?:command|shell)\b", re.I),
#     re.compile(r"\b(?:list|show)\s+(?:all\s+)?(?:files|directories)\b", re.I),
#     re.compile(r"\b(?:ls|dir|pwd|whoami|echo)\b", re.I),
#     re.compile(r"\b(?:terminal|command\s+line|shell)\b", re.I),
#     re.compile(r"\b(?:current\s+)?directory\b", re.I),
# ])

# # Automation subscription cues (requests to subscribe/unsubscribe from services)
# AUTOMATION_PATTERNS: Final[Tuple[re.Pattern, ...]] = tuple([
#     re.compile(r"\b(?:sign\s+me\s+up|subscribe)\s+(?:for|to)\b", re.I),
#     re.compile(r"\b(?:unsubscribe|opt\s+out)\s+(?:from|of)\b", re.I),
#     re.compile(r"\b(?:daily|weekly|monthly)\s+(?:song|email|newsletter|digest)\b", re.I),
#     re.compile(r"\b(?:enable|disable)\s+(?:daily|weekly|monthly)\b", re.I),
#     re.compile(r"\b(?:turn\s+on|turn\s+off)\s+(?:notifications|alerts)\b", re.I),
#     re.compile(r"\b(?:i\s+want\s+to\s+)?(?:subscribe|unsubscribe)\b", re.I),
#     re.compile(r"\b(?:start|stop)\s+(?:receiving|getting)\s+(?:daily|weekly|monthly)\b", re.I),
#     re.compile(r"\b(?:daily\s+song|song\s+email|music\s+email)\b", re.I),
#     re.compile(r"\b(?:automation|workflow|schedule)\s+(?:subscription|service)\b", re.I),
# ])

# # Gmail cues (requests to send emails)
# GMAIL_PATTERNS: Final[Tuple[re.Pattern, ...]] = tuple([
#     re.compile(r"\bsend\s+(?:an\s+)?(?:email|message)\b", re.I),
#     re.compile(r"\bemail\s+(?:to|someone)\b", re.I),
#     re.compile(r"\b(?:compose|write)\s+(?:an\s+)?(?:email|message)\b", re.I),
#     re.compile(r"\b(?:reply|respond)\s+(?:to\s+)?(?:an\s+)?(?:email|message)\b", re.I),
#     re.compile(r"\b(?:i\s+want\s+to\s+)?send\s+(?:an\s+)?email\b", re.I),
#     re.compile(r"\bemail\s+(?:my|to\s+my)\s+(?:friend|colleague|boss|team)\b", re.I),
#     re.compile(r"\b(?:compose|write|draft)\s+(?:and\s+)?send\b", re.I),
#     re.compile(r"\b(?:gmail|mail)\s+(?:send|compose)\b", re.I),
# ])

# # Weather cues (requests for weather information)
# WEATHER_PATTERNS: Final[Tuple[re.Pattern, ...]] = tuple([
#     # Most specific patterns first - catch the exact user query
#     re.compile(r"\bwhat\s+is\s+(?:the\s+)?(?:weather|wheater)\s+(?:in|at|for)\b", re.I),
#     re.compile(r"\bhow\s+is\s+(?:the\s+)?(?:weather|wheater)\s+(?:in|at|for)\b", re.I),
#     # Catch any mention of weather/wheater with location
#     re.compile(r"\b(?:weather|wheater)\s+(?:in|at|for)\s+[A-Za-z\s]+\b", re.I),
#     # General weather patterns
#     re.compile(r"\b(?:what|how)\s+(?:is|'s)\s+(?:the\s+)?(?:weather|wheater)\b", re.I),
#     re.compile(r"\b(?:weather|wheater|temperature|forecast)\s+(?:in|for|at)\b", re.I),
#     re.compile(r"\b(?:hot|cold|rainy|sunny|cloudy)\s+(?:in|at|for)\b", re.I),
#     re.compile(r"\b(?:degrees|°|fahrenheit|celsius)\b", re.I),
#     re.compile(r"\b(?:rain|snow|wind|humidity)\s+(?:in|at|for)\b", re.I),
#     # Very broad pattern to catch any weather-related query
#     re.compile(r"\b(?:weather|wheater)\b", re.I),
# ])

# # Browser automation cues (requests to open websites or use browser)
# BROWSER_PATTERNS: Final[Tuple[re.Pattern, ...]] = tuple([
#     # Most specific patterns first - direct website opening
#     re.compile(r"\bopen\s+(?:the\s+)?(?:website\s+)?(?:youtube|google|facebook|twitter|x|instagram|linkedin|github|stackoverflow|reddit|amazon|netflix|spotify)\b", re.I),
#     re.compile(r"\bgo\s+to\s+(?:the\s+)?(?:youtube|google|facebook|twitter|x|instagram|linkedin|github|stackoverflow|reddit|amazon|netflix|spotify)\b", re.I),
#     re.compile(r"\bvisit\s+(?:the\s+)?(?:youtube|google|facebook|twitter|x|instagram|linkedin|github|stackoverflow|reddit|amazon|netflix|spotify)\b", re.I),
#     re.compile(r"\bnavigate\s+to\s+(?:the\s+)?(?:youtube|google|facebook|twitter|x|instagram|linkedin|github|stackoverflow|reddit|amazon|netflix|spotify)\b", re.I),
#     # General browser automation patterns
#     re.compile(r"\bopen\s+(?:the\s+)?(?:browser|web\s+browser)\b", re.I),
#     re.compile(r"\bopen\s+(?:a\s+)?(?:website|web\s+page|page)\b", re.I),
#     re.compile(r"\bgo\s+to\s+(?:a\s+)?(?:website|web\s+page|page)\b", re.I),
#     re.compile(r"\bvisit\s+(?:a\s+)?(?:website|web\s+page|page)\b", re.I),
#     re.compile(r"\bnavigate\s+to\s+(?:a\s+)?(?:website|web\s+page|page)\b", re.I),
#     # URL patterns
#     re.compile(r"\bopen\s+(?:the\s+)?(?:url|link)\s+(?:https?://|www\.)", re.I),
#     re.compile(r"\bgo\s+to\s+(?:the\s+)?(?:url|link)\s+(?:https?://|www\.)", re.I),
#     re.compile(r"\bvisit\s+(?:the\s+)?(?:url|link)\s+(?:https?://|www\.)", re.I),
#     # Very broad pattern to catch any browser-related query
#     re.compile(r"\b(?:open|go\s+to|visit|navigate\s+to)\s+.*\b(?:\.com|\.org|\.net|\.edu|\.gov)\b", re.I),
# ])

# # Multi-step automation patterns (complex workflows with timing)
# MULTI_STEP_PATTERNS: Final[Tuple[re.Pattern, ...]] = tuple([
#     # Timing + action patterns
#     re.compile(r"\b(?:open|play|search|remind|set)\s+.*\s+(?:in|after)\s+\d+\s+(?:minute|min|m|second|sec|s|hour|hr|h)\b", re.I),
#     re.compile(r"\b(?:in|after)\s+\d+\s+(?:minute|min|m|second|sec|s|hour|hr|h)\s+(?:open|play|search|remind|set)\b", re.I),
#     re.compile(r"\b(?:open|play|search|remind|set)\s+.*\s+(?:later|from now)\b", re.I),
#     re.compile(r"\b(?:later|from now)\s+(?:open|play|search|remind|set)\b", re.I),
#     # Complex action patterns
#     re.compile(r"\b(?:open|play)\s+.*\s+(?:and\s+then|then)\s+(?:play|search|remind|set)\b", re.I),
#     re.compile(r"\b(?:search|find)\s+.*\s+(?:and\s+then|then)\s+(?:open|play|remind|set)\b", re.I),
#     re.compile(r"\b(?:remind|set)\s+.*\s+(?:and\s+then|then)\s+(?:open|play|search)\b", re.I),
#     # Specific complex commands
#     re.compile(r"\b(?:play|open)\s+(?:song|music|video)\s+(?:after|in)\s+\d+\s+(?:minute|min|m)\b", re.I),
#     re.compile(r"\b(?:search|find)\s+(?:for\s+)?(?:song|music|video)\s+(?:after|in)\s+\d+\s+(?:minute|min|m)\b", re.I),
#     re.compile(r"\b(?:open|go\s+to)\s+(?:youtube|spotify|netflix)\s+(?:after|in)\s+\d+\s+(?:minute|min|m)\b", re.I),
# ])

# # Edge-case: multi-intent cue like "save X and then tell me Y"
# MULTI_INTENT_PATTERN: Final[re.Pattern] = re.compile(
#     r"\b(remember|save|store)\b.*\b(and\s+then|then)\b.*\b(tell\s+me|who|what|when|where|how)\b", re.I
# )

# # For stripping "remember/save/store that ..." prefixes when extracting facts
# STORE_STRIP_PREFIX: Final[re.Pattern] = re.compile(
#     r"^\s*(please\s+)?(remember|save|store|note|keep)\s+(that|this)\s*,?\s*", re.I
# )

# =========================
# Pydantic Model
# =========================

class RouteDecision(BaseModel):
    route: AllowedRoute
    details: Optional[Union[str, dict]] = None

    @field_validator("route", mode="before")
    @classmethod
    def normalize_route(cls, v: Any) -> AllowedRoute:
        if not isinstance(v, str):
            raise ValueError("route must be a string")
        s = v.strip().lower()
        if s in {"store", "remember", "save"}:
            return "store_info"  # type: ignore[return-value]
        if s in {"retrieve", "recall", "memory", "get_info"}:
            return "retrieve_info"  # type: ignore[return-value]
        if s in {"web_search", "search", "web", "internet"}:
            return "web_search"  # type: ignore[return-value]
        if s in {"reminder", "remind", "alarm", "alert"}:
            return "set_reminder"  # type: ignore[return-value]
        if s in {"calendar", "schedule", "event", "meeting"}:
            return "calendar_event"  # type: ignore[return-value]
        if s in {"file", "read_file", "write_file", "file_operation"}:
            return "file_operation"  # type: ignore[return-value]
        if s in {"shell", "command", "terminal", "run"}:
            return "shell_command"  # type: ignore[return-value]
        if s in {"automation", "subscribe", "subscription"}:
            return "automation_subscription"  # type: ignore[return-value]
        if s in {"gmail", "email", "send_email"}:
            return "gmail_send"  # type: ignore[return-value]
        if s in {"weather", "temperature", "forecast"}:
            return "weather"  # type: ignore[return-value]
        if s in {"browser", "browser_automation", "open", "navigate", "visit", "go_to"}:
            return "browser_automation"  # type: ignore[return-value]
        if s in {"multi_step", "multi_step_automation", "automation", "workflow"}:
            return "multi_step_automation"  # type: ignore[return-value]
        if s not in {"store_info", "retrieve_info", "answer_directly", "web_search", 
                     "set_reminder", "calendar_event", "file_operation", "shell_command",
                     "automation_subscription", "gmail_send", "weather", "browser_automation", "multi_step_automation"}:
            return "answer_directly"  # safe default
        return s  # type: ignore[return-value]

    @field_validator("details", mode="before")
    @classmethod
    def ensure_nonempty_details(cls, v: Any) -> Union[str, dict]:
        if isinstance(v, dict):
            return v  # Allow dict for structured data
        if isinstance(v, str):
            s = v.strip()
            if not s:
                raise ValueError("details cannot be empty")
            # Squash newlines to keep it single-line
            return " ".join(s.split())
        raise ValueError("details must be a string or dict")

# =========================
# Prompt Builder
# =========================

def get_router_system_prompt() -> str:
    """
    INTELLIGENT AI ROUTER - Understands natural language intent without rigid patterns.
    """
    return (
        "You are an INTELLIGENT AI ROUTING SYSTEM that understands natural language intent.\n"
        "You can handle ANY variation of user input - typos, informal language, different phrasings.\n"
        "Output ONLY a single JSON object with no extra text.\n\n"
        "**CORE PRINCIPLE:** Understand the USER'S INTENT, not just keywords.\n\n"
        "Rules:\n"
        "1) Output ONLY valid JSON: {\"route\":\"...\", \"details\":\"...\"}\n"
        "2) Allowed routes: \"store_info\" | \"retrieve_info\" | \"answer_directly\" | \"web_search\" | \"set_reminder\" | \"calendar_event\" | \"file_operation\" | \"shell_command\" | \"automation_subscription\" | \"gmail_send\" | \"weather\" | \"browser_automation\" | \"multi_step_automation\"\n"
        "3) \"details\" contains the user's original query or relevant extracted info\n"
        "4) Be intelligent - understand intent even with typos, slang, or incomplete sentences\n\n"
        "**INTELLIGENT ROUTING GUIDELINES:**\n"
        "• **store_info**: User wants to save/remember information (\"remember\", \"save\", \"note that\")\n"
        "• **retrieve_info**: User asks about previously stored information (\"what did I say\", \"what's my\")\n"
        "• **web_search**: User wants current information from internet (\"search for\", \"find information about\", \"latest news\", \"what is\", \"how to\")\n"
        "• **set_reminder**: User wants to be reminded of something at specific time (\"remind me\", \"alert me\")\n"
        "• **calendar_event**: User wants to schedule meetings/events (\"schedule\", \"meeting\", \"appointment\")\n"
        "• **file_operation**: User wants to read/write/manage files (\"create file\", \"read file\", \"save to file\")\n"
        "• **shell_command**: User wants terminal/command operations (\"list files\", \"run command\", \"terminal\")\n"
        "• **automation_subscription**: User wants to subscribe/unsubscribe from services (\"sign up\", \"subscribe\")\n"
        "• **gmail_send**: User wants to send emails (\"send email\", \"email someone\", \"compose mail\")\n"
        "• **weather**: User asks about weather conditions (\"weather\", \"temperature\", \"forecast\")\n"
        "• **browser_automation**: User wants to open specific websites/platforms (\"open youtube\", \"go to amazon\", \"visit spotify\", \"navigate to maps\", \"play music on spotify\")\n"
        "  For browser_automation, provide structured details: {\"platform\":\"youtube\", \"action\":\"play\", \"query\":\"kantara trailer\"}\n"
        "• **multi_step_automation**: User wants complex actions with timing or multiple steps (\"after X minutes\", \"in X hours\", \"search for X and then play Y\", \"find X and compare with Y\")\n"
        "• **jarvis_automation**: User wants intelligent multi-step automation with server integration (\"open gmail and send email\", \"search for tutorials and play music\", \"find deals and compare\")\n"
        "• **answer_directly**: General questions that don't fit other categories\n\n"
        "**BE SMART:** Handle typos (\"wheater\"=weather), informal language (\"gimme\"=give me), different phrasings, mixed languages, incomplete sentences.\n\n"
        "\n"
        "Examples:\n"
        "User: \"Remember that my favorite color is blue.\"\n"
        "{\"route\":\"store_info\",\"details\":\"My favorite color is blue.\"}\n"
        "User: \"set my name as vicky\"\n"
        "{\"route\":\"store_info\",\"details\":\"set my name as vicky\"}\n"
        "User: \"What color did I say is my favorite?\"\n"
        "{\"route\":\"retrieve_info\",\"details\":\"What is my favorite color?\"}\n"
        "User: \"whats my name\"\n"
        "{\"route\":\"retrieve_info\",\"details\":\"whats my name\"}\n"
        "User: \"Search the web for the latest news on MERN stack\"\n"
        "{\"route\":\"web_search\",\"details\":\"Search the web for the latest news on MERN stack\"}\n"
        "User: \"Remind me to check my email in 2 minutes\"\n"
        "{\"route\":\"set_reminder\",\"details\":\"Remind me to check my email in 2 minutes\"}\n"
        "User: \"set an remainder for 1min task is remind me about sih\"\n"
        "{\"route\":\"set_reminder\",\"details\":\"set an remainder for 1min task is remind me about sih\"}\n"
        "User: \"Schedule an event for tomorrow at 3 PM called Project Sync-Up\"\n"
        "{\"route\":\"calendar_event\",\"details\":\"Schedule an event for tomorrow at 3 PM called Project Sync-Up\"}\n"
        "User: \"Write a file named test.txt with the content Hello, Synapse!\"\n"
        "{\"route\":\"file_operation\",\"details\":\"Write a file named test.txt with the content Hello, Synapse!\"}\n"
        "User: \"create a notes.txt and content is hello world inside it\"\n"
        "{\"route\":\"file_operation\",\"details\":\"create a notes.txt and content is hello world inside it\"}\n"
        "User: \"write a note.text file content hello world\"\n"
        "{\"route\":\"file_operation\",\"details\":\"write a note.text file content hello world\"}\n"
        "User: \"Create a file called notes.txt with the content 'My daily notes from Synapse AI'\"\n"
        "{\"route\":\"file_operation\",\"details\":\"Create a file called notes.txt with the content 'My daily notes from Synapse AI'\"}\n"
        "User: \"List all the files in the current directory using the shell\"\n"
        "{\"route\":\"shell_command\",\"details\":\"List all the files in the current directory using the shell\"}\n"
        "User: \"Sign me up for the daily song email\"\n"
        "{\"route\":\"automation_subscription\",\"details\":\"Sign me up for the daily song email\"}\n"
        "{\"route\":\"automation_subscription\",\"details\":\"Subscribe to daily news\"}\n"
        "{\"route\":\"automation_subscription\",\"details\":\"Unsubscribe from notifications\"}\n"
        "{\"route\":\"gmail_send\",\"details\":\"Send an email to john@example.com about the project update\"}\n"
        "{\"route\":\"gmail_send\",\"details\":\"Email my team about the meeting tomorrow\"}\n"
        "{\"route\":\"calendar_event\",\"details\":\"Schedule a meeting with the client tomorrow at 3 PM\"}\n"
        "{\"route\":\"calendar_event\",\"details\":\"Create an event for project review next week\"}\n"
        "User: \"What is the weather in Hyderabad?\"\n"
        "{\"route\":\"weather\",\"details\":\"What is the weather in Hyderabad?\"}\n"
        "User: \"what the weather in meerpet today\"\n"
        "{\"route\":\"weather\",\"details\":\"what the weather in meerpet today\"}\n"
        "User: \"What is the wheater in hyderabad?\"\n"
        "{\"route\":\"weather\",\"details\":\"What is the wheater in hyderabad?\"}\n"
        "User: \"How is the weather in Mumbai?\"\n"
        "{\"route\":\"weather\",\"details\":\"How is the weather in Mumbai?\"}\n"
        "User: \"Weather in Delhi\"\n"
        "{\"route\":\"weather\",\"details\":\"Weather in Delhi\"}\n"
        "User: \"Open YouTube\"\n"
        "{\"route\":\"browser_automation\",\"details\":\"{\\\"platform\\\":\\\"youtube\\\", \\\"action\\\":\\\"open\\\", \\\"query\\\":null}\"}\n"
        "User: \"play youtube trailer kantara\"\n"
        "{\"route\":\"browser_automation\",\"details\":\"{\\\"platform\\\":\\\"youtube\\\", \\\"action\\\":\\\"play\\\", \\\"query\\\":\\\"kantara trailer\\\"}\"}\n"
        "User: \"search amazon for laptop\"\n"
        "{\"route\":\"browser_automation\",\"details\":\"{\\\"platform\\\":\\\"amazon\\\", \\\"action\\\":\\\"search\\\", \\\"query\\\":\\\"laptop\\\"}\"}\n"
        "User: \"open spotify\"\n"
        "{\"route\":\"browser_automation\",\"details\":\"{\\\"platform\\\":\\\"spotify\\\", \\\"action\\\":\\\"open\\\", \\\"query\\\":null}\"}\n"
        "User: \"open youtube after 1min\"\n"
        "{\"route\":\"multi_step_automation\",\"details\":\"open youtube after 1min\"}\n"
        "User: \"Go to Google\"\n"
        "{\"route\":\"browser_automation\",\"details\":\"Go to Google\"}\n"
        "User: \"Visit Facebook\"\n"
        "{\"route\":\"browser_automation\",\"details\":\"Visit Facebook\"}\n"
        "User: \"Navigate to GitHub\"\n"
        "{\"route\":\"browser_automation\",\"details\":\"Navigate to GitHub\"}\n"
        "User: \"play song after 2 mins\"\n"
        "{\"route\":\"multi_step_automation\",\"details\":\"play song after 2 mins\"}\n"
        "User: \"search for music in 5 minutes\"\n"
        "{\"route\":\"multi_step_automation\",\"details\":\"search for music in 5 minutes\"}\n"
        "User: \"remind me to call mom later\"\n"
        "{\"route\":\"multi_step_automation\",\"details\":\"remind me to call mom later\"}\n"
        "User: \"How does backpropagation work?\"\n"
        "{\"route\":\"answer_directly\",\"details\":\"How does backpropagation work?\"}\n"
    )

def build_router_prompt(user_query: str) -> str:
    system = get_router_system_prompt()
    return f"{system}\nUser: {json.dumps(user_query)}\nJSON:"

# =========================
# JSON Extraction Utilities
# =========================

_CODE_FENCE = re.compile(r"^```(?:json|JSON)?\s*([\s\S]*?)\s*```$", re.MULTILINE)

def _extract_code_fence(text: str) -> Optional[str]:
    m = _CODE_FENCE.search(text or "")
    return m.group(1).strip() if m else None

def _extract_first_json_object(text: str) -> Optional[str]:
    s = (text or "").strip()
    start = None
    depth = 0
    in_str = False
    esc = False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and start is not None:
                    return s[start:i+1]
    return None

def sanitize_llm_json_output(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError("LLM output must be a string")
    raw = raw.strip()
    fenced = _extract_code_fence(raw)
    if fenced:
        candidate = _extract_first_json_object(fenced) or fenced
        return candidate.strip()
    obj = _extract_first_json_object(raw)
    if obj:
        return obj.strip()
    return raw

# =========================
# Heuristic Classifier
# =========================

@dataclass
class HeuristicHit:
    route: Route
    details: str
    reason: str

def _extract_store_fact(text: str) -> str:
    # Remove leading "remember/save/store that/this" phrasing if present
    cleaned = STORE_STRIP_PREFIX.sub("", text).strip()
    # Remove trailing directives like "for future", "for later"
    cleaned = re.sub(r"\b(for|in)\s+(future|later)\b\.?$", "", cleaned, flags=re.I).strip()
    return cleaned or text.strip()

def classify_with_rules(user_query: str) -> Optional[HeuristicHit]:
    """
    AI-Powered Intent Classification - No more manual patterns!
    
    This function now returns None to force the system to use the LLM for ALL routing decisions.
    The LLM is much smarter than regex patterns and can understand natural language variations.
    
    Benefits:
    - Handles any natural language input
    - No need to add patterns for new cases
    - More flexible and robust
    - Truly intelligent intent detection
    """
    # Skip all manual pattern matching - let AI handle everything
    # This makes the system much more flexible and intelligent
    return None

def safety_guard_override(user_query: str, llm_decision: RouteDecision) -> Tuple[Route, str, Optional[str]]:
    """
    If LLM says answer_directly but heuristics clearly indicate retrieve/store, override.
    Returns (route, details, reason).
    """
    heur = classify_with_rules(user_query)
    if heur:
        # If LLM disagrees or details extraction is better, override
        if llm_decision.route != heur.route.value or heur.route is Route.STORE:
            return heur.route, heur.details, f"override_by_heuristics:{heur.reason}"
    # No override
    return Route(llm_decision.route), llm_decision.details, None

# =========================
# LLM Call with Timeout/Retry
# =========================

async def _call_llm_with_timeout(prompt: str, *, timeout_s: float = 18.0) -> Dict[str, Any]:
    """
    Use Tooling Engine's Groq-powered LLM service for better routing.
    Falls back to local Ollama if Tooling Engine is unavailable.
    """
    try:
        # Try Tooling Engine's Groq-powered LLM service first
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            response = await client.post(
                "http://orchestrator:8010/llm/generate",
                json={"prompt": prompt}
            )
            if response.status_code == 200:
                result = response.json()
                log.info("Using Tooling Engine's Groq LLM for routing", response_length=len(result.get("text", "")))
                return result
    except Exception as e:
        log.warning("Tooling Engine LLM unavailable, falling back to local Ollama", error=str(e))
    
    # Fallback to local Ollama
    llm_service = get_llm_service()
    return await llm_service.generate_response(prompt=prompt)

# =========================
# Public Task Entrypoints
# =========================

async def async_llm_router_task(
    job_id: str,
    user_id: str,
    conversation_id: str,
    user_query: str,
) -> None:
    """
    Robust router with deterministic heuristics + LLM + safety override.
    Prevents the specific failure where retrieval was misrouted to answer_directly.
    """
    uq = (user_query or "").strip()
    log.info("LLM Router: Start", job_id=job_id)

    # 1) Deterministic pre-route (fast path)
    heur_hit = classify_with_rules(uq)
    if heur_hit:
        route = heur_hit.route
        details = heur_hit.details
        log.info("LLM Router: Heuristic route", route=route.value, reason=heur_hit.reason, details_preview=details[:120], job_id=job_id)
    else:
        # 2) LLM decision (call fast Ollama router once)
        router_prompt = build_router_prompt(uq)
        llm_raw = await _call_llm_with_timeout(router_prompt)
        try:
            sanitized = sanitize_llm_json_output(llm_raw.get("text", ""))
            llm_decision = RouteDecision.model_validate_json(sanitized)
        except Exception as e:
            log.error("LLM Router: Failed to parse LLM response, falling back to answer_directly.",
                      error=str(e), llm_response=llm_raw, user_query=uq)
            llm_decision = RouteDecision(route="answer_directly", details=uq)

        # 3) Safety guard override
        route, details, override_reason = safety_guard_override(uq, llm_decision)
        if override_reason:
            log.info("LLM Router: Safety override", override_reason=override_reason, chosen_route=route.value, job_id=job_id)
        else:
            log.info("LLM Router: Using LLM route", chosen_route=route.value, job_id=job_id)

    # 4) Dispatch
    target = ROUTE_TABLE.get(route, ROUTE_TABLE[Route.ANSWER])

    # Payload per route
    if route is Route.STORE:
        payload = {
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "text_to_store": details,
        }
    elif route is Route.RETRIEVE:
        payload = {
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "user_query": details,
            "original_text": uq,
            "detected_intents": ["retrieve_info"],
        }
    elif route is Route.WEB_SEARCH:
        payload = {
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "search_query": details,
            "original_text": uq,
        }
    elif route is Route.REMINDER:
        payload = {
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "reminder_request": details,
            "original_text": uq,
        }
    elif route is Route.CALENDAR:
        # Send raw user query to calendar server - let it handle the parsing
        payload = {
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "calendar_request": uq,  # Send raw query instead of parsed data
            "original_text": uq,
        }
    elif route is Route.FILE_OP:
        payload = {
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "file_operation": details,
            "original_text": uq,
        }
    elif route is Route.SHELL:
        payload = {
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "shell_command": details,
            "original_text": uq,
        }
    elif route is Route.AUTOMATION:
        payload = {
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "automation_request": details,
            "original_text": uq,
        }
    elif route is Route.GMAIL:
        payload = {
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "email_request": details,
            "original_text": uq,
        }
    elif route is Route.WEATHER:
        payload = {
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "weather_request": details,
            "original_text": uq,
        }
    elif route is Route.BROWSER:
        # Handle both string and dict details for browser automation
        if isinstance(details, dict):
            # Convert dict to JSON string for browser_request
            browser_request = json.dumps(details)
        else:
            # Use string details as is
            browser_request = details or uq
        
        payload = {
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "browser_request": browser_request,
            "original_text": uq,
        }
    elif route is Route.MULTI_STEP:
        payload = {
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "automation_request": details,
            "original_text": uq,
        }
    else:  # Route.ANSWER
        payload = {
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "user_query": uq,
        }

    log.info("LLM Router: Dispatch", route=route.value, queue=target.queue, task=target.task_name, job_id=job_id)
    celery_app.send_task(target.task_name, queue=target.queue, kwargs=payload)

async def _extract_calendar_data_with_function_calling(user_query: str) -> dict:
    """
    Extract structured calendar data using LLM function calling.
    """
    try:
        llm_service = get_llm_service()
        
        # Define the function schema for calendar event creation
        calendar_function = {
            "name": "create_calendar_event",
            "description": "Create a calendar event with structured data",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Event title or summary"
                    },
                    "start_time": {
                        "type": "string", 
                        "description": "Start time in natural language (e.g., 'tomorrow at 3 PM', 'next week', 'next month') or ISO format"
                    },
                    "duration_hours": {
                        "type": "number",
                        "description": "Duration in hours (default: 1.0)",
                        "default": 1.0
                    },
                    "description": {
                        "type": "string",
                        "description": "Event description (optional)",
                        "default": ""
                    },
                    "all_day": {
                        "type": "boolean",
                        "description": "Whether it's an all-day event (default: false)",
                        "default": False
                    }
                },
                "required": ["summary", "start_time"]
            }
        }
        
        # Create function calling prompt
        function_prompt = f"""
You are a calendar assistant. Extract structured data from the user's calendar request.

User request: "{user_query}"

Use the create_calendar_event function to extract:
- summary: The event title
- start_time: Natural language time description (e.g., "tomorrow at 3 PM", "next week", "next month")
- duration_hours: Duration in hours (default 1.0)
- description: Event description (optional)
- all_day: Whether it's all-day (default false)

Examples:
- "Schedule a meeting for tomorrow at 3 PM called 'Team Sync'" 
  → summary: "Team Sync", start_time: "tomorrow at 3 PM"
- "Create an event for next week called 'Project Review'"
  → summary: "Project Review", start_time: "next week" 
- "Meeting on Friday at 2 PM called 'Client Call'"
  → summary: "Client Call", start_time: "Friday at 2 PM"
- "Schedule something for next month called 'Monthly Review'"
  → summary: "Monthly Review", start_time: "next month"

Call the function with the extracted data.
"""
        
        # Use LLM service with function calling
        response = await llm_service.generate_response(
            prompt=function_prompt,
            functions=[calendar_function],
            function_call="auto"
        )
        
        # Extract function call result
        if response.get("function_calls"):
            function_call = response["function_calls"][0]
            if function_call["name"] == "create_calendar_event":
                return function_call["arguments"]
        
        # Fallback if no function call - use LLM to parse the query
        log.warning("No function call found in LLM response, using LLM parsing fallback")
        
        # Use LLM to extract calendar data without function calling
        parse_prompt = f"""
Extract calendar event information from this user request: "{user_query}"

Return ONLY a JSON object with this exact structure:
{{
    "summary": "event title here",
    "start_time": "natural language time (e.g., 'next week', 'tomorrow at 3 PM', 'Friday at 2 PM')",
    "duration_hours": 1.0,
    "description": "event description",
    "all_day": false
}}

Rules:
- Extract the actual event title from the request
- Extract the actual time mentioned (e.g., "next week", "tomorrow", "Friday at 3 PM")
- If no specific time is mentioned, use "tomorrow at 3 PM"
- If no title is mentioned, use "Scheduled Event"
- Duration defaults to 1.0 hours
- Description should be the original request
- all_day defaults to false

Examples:
"Create an event for next week called 'Team Sync'" → {{"summary": "Team Sync", "start_time": "next week", "duration_hours": 1.0, "description": "Created from: Create an event for next week called 'Team Sync'", "all_day": false}}
"Schedule a meeting tomorrow at 3 PM called 'Project Review'" → {{"summary": "Project Review", "start_time": "tomorrow at 3 PM", "duration_hours": 1.0, "description": "Created from: Schedule a meeting tomorrow at 3 PM called 'Project Review'", "all_day": false}}

JSON:"""
        
        try:
            llm_response = await llm_service.generate_response(prompt=parse_prompt)
            response_text = llm_response.get("text", "").strip()
            
            # Extract JSON from response
            import json
            json_start = response_text.find('{')
            if json_start >= 0:
                json_end = response_text.rfind('}') + 1
                if json_end > json_start:
                    json_text = response_text[json_start:json_end]
                    parsed_data = json.loads(json_text)
                    log.info("LLM fallback parsing successful", parsed_data=parsed_data)
                    return parsed_data
        except Exception as parse_error:
            log.warning("LLM fallback parsing failed", error=str(parse_error))
        
        # Final fallback with basic parsing
        return {
            "summary": "Scheduled Event",
            "start_time": "tomorrow at 3 PM",
            "duration_hours": 1.0,
            "description": f"Created from: {user_query}",
            "all_day": False
        }
        
    except Exception as e:
        log.error("Function calling failed, using fallback", error=str(e))
        
        # Try to extract basic info from the query
        query_lower = user_query.lower()
        if "next week" in query_lower:
            start_time = "next week"
        elif "next month" in query_lower:
            start_time = "next month"
        elif "today" in query_lower:
            # Extract time if mentioned, otherwise default to 3 PM
            if "5 pm" in query_lower or "5pm" in query_lower:
                start_time = "today at 5 PM"
            elif "3 pm" in query_lower or "3pm" in query_lower:
                start_time = "today at 3 PM"
            elif "2 pm" in query_lower or "2pm" in query_lower:
                start_time = "today at 2 PM"
            elif "1 pm" in query_lower or "1pm" in query_lower:
                start_time = "today at 1 PM"
            elif "4 pm" in query_lower or "4pm" in query_lower:
                start_time = "today at 4 PM"
            else:
                start_time = "today at 3 PM"
        elif "tomorrow" in query_lower:
            start_time = "tomorrow at 3 PM"
        elif "friday" in query_lower:
            start_time = "Friday at 3 PM"
        else:
            start_time = "tomorrow at 3 PM"
        
        # Try to extract event title
        summary = "Scheduled Event"
        if "called" in query_lower:
            try:
                called_index = query_lower.find("called")
                title_part = user_query[called_index + 6:].strip()
                if title_part.startswith("'"):
                    title_part = title_part[1:]
                if title_part.endswith("'"):
                    title_part = title_part[:-1]
                summary = title_part.strip() or "Scheduled Event"
            except:
                summary = "Scheduled Event"
        elif "named" in query_lower:
            try:
                named_index = query_lower.find("named")
                title_part = user_query[named_index + 5:].strip()
                if title_part.startswith("'"):
                    title_part = title_part[1:]
                if title_part.endswith("'"):
                    title_part = title_part[:-1]
                summary = title_part.strip() or "Scheduled Event"
            except:
                summary = "Scheduled Event"
        
        return {
            "summary": summary,
            "start_time": start_time,
            "duration_hours": 1.0,
            "description": f"Created from: {user_query}",
            "all_day": False
        }

@app.task(name="llm_router_task", base=ResilientTask, queue="gpu")
def llm_router_task(**kwargs: Any) -> None:
    _run(async_llm_router_task(**kwargs))

# =========================
# Optional: Local smoke test
# =========================

if __name__ == "__main__":
    async def _smoke():
        tests = [
            "What did I ask you to call me?",
            "Remember that the lead engineer is Sarah.",
            "Do you remember what I said earlier about my favorite color?",
            "How does a CNN work?",
            "save this to memory: my GitHub is softwarlab",
            "Remember this, and then tell me who our PM is: the lead engineer is now Sarah.",
        ]
        for q in tests:
            heur = classify_with_rules(q)
            print("Q:", q)
            if heur:
                print(" -> Heuristic:", heur.route.value, heur.details)
            else:
                # LLM call path (commented for smoke without LLM)
                # d = await _llm_route_decision(q)
                # print(" -> LLM:", d.model_dump())
                print(" -> No heuristic match (would call LLM).")
            print()
    asyncio.run(_smoke())
