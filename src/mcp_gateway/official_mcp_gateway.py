"""
Official MCP Gateway Implementation
Uses the official MCP SDK to create a compliant MCP server
that bridges to your existing FastAPI microservices
"""
import asyncio
import json
import logging
from typing import Dict, Any, Optional, List

import httpx
import structlog
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

from fastapi import FastAPI, HTTPException
from fastapi.openapi.utils import get_openapi
import uvicorn

# If this module exists in your project
from tool_registry import MCPToolRegistry

# Configure logging
logging.basicConfig(level=logging.INFO)
log = structlog.get_logger(__name__)

# Create MCP server instance
mcp = FastMCP("synapse-gateway")

# Server configuration - maps to your existing microservices
SERVER_URLS = {
    "weather_server": "http://weather_server:8006",
    "browser_server": "http://browser_server:8005", 
    "advanced_browser_server": "http://advanced_browser_server:8011",
    "web_search_server": "http://web_search_server:8001",
    "gmail_server": "http://gmail_server:8008",
    "google_calendar_server": "http://google_calendar_server:8007",
    "reminder_server": "http://reminder_server:8003",
    "file_access_server": "http://file_access_server:8002",
    "shell_server": "http://shell_server:8004",
    "automation_server": "http://automation_server:8009",
    "jarvis_automation_server": "http://jarvis_automation_server:8012",
}

# Tool to server mapping (not used directly below, kept as-is)
TOOL_SERVER_MAPPING = {
    # Weather tools
    "get_weather": "weather_server",
    # YouTube/Browser tools
    "open_url": "browser_server",
    "navigate": "browser_server",
    "click": "browser_server",
    "type": "browser_server",
    "screenshot": "browser_server",
    "youtube_search_and_play": "browser_server",
    "youtube_voice_control": "browser_server",
    "youtube_play_trending": "browser_server",
    "browser_automation": "browser_server",
    "open_website": "browser_server",
    "search_web": "browser_server",
    "play_media": "browser_server",
    "shop_online": "browser_server",
    "navigate_maps": "browser_server",
    "access_web_apps": "browser_server",
    # Scheduling tools
    "set_daily_schedule": "reminder_server",
    "set_alarm": "reminder_server",
    "set_reminder": "reminder_server",
    "list_schedules": "reminder_server",
    "cancel_schedule": "reminder_server",
    # File tools
    "read_file": "file_access_server",
    "write_file": "file_access_server",
    "create_file": "file_access_server",
    "update_file": "file_access_server",
    "search_file": "file_access_server",
    "list_files": "file_access_server",
    "delete_file": "file_access_server",
    # Web search
    "web_search": "web_search_server",
    "search": "web_search_server",
    # Email
    "send_email": "gmail_server",
    # Calendar
    "create_event": "google_calendar_server",
    "list_events": "google_calendar_server",
    "update_event": "google_calendar_server",
    "delete_event": "google_calendar_server",
    # Shell
    "shell_command": "shell_server",
    "run_command": "shell_server",
    # Automation
    "run_automation": "automation_server",
}

class ExecArgs(BaseModel):
    """Arguments for executing tools on microservices"""
    server: str
    tool: str
    args: Dict[str, Any]

@mcp.tool()
async def http_execute(server: str, tool: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Bridge call to legacy REST tool servers.
    """
    try:
        base_url = SERVER_URLS.get(server)
        if not base_url:
            return {"error": f"Unknown server: {server}"}
        endpoint = f"{base_url}/execute/{tool}"
        log.info("Executing tool call", server=server, tool=tool, endpoint=endpoint)
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(endpoint, json=args)
            response.raise_for_status()
            result = response.json()
            log.info("Tool call successful", server=server, tool=tool, status=response.status_code)
            return result
    except httpx.HTTPStatusError as e:
        log.error("HTTP error in tool call", server=server, tool=tool, status=e.response.status_code)
        return {"error": f"HTTP {e.response.status_code}: {e.response.text}"}
    except Exception as e:
        log.error("Tool call failed", server=server, tool=tool, error=str(e))
        return {"error": f"Tool call failed: {str(e)}"}

@mcp.tool()
async def get_weather(location: str, detailed: bool = False) -> Dict[str, Any]:
    return await http_execute("weather_server", "get_weather", {
        "location": location,
        "detailed": detailed
    })

@mcp.tool()
async def youtube_search_and_play(query: str) -> Dict[str, Any]:
    return await http_execute("browser_server", "youtube_search_and_play", {
        "query": query
    })

@mcp.tool()
async def youtube_voice_control(voice_command: str, volume_level: Optional[int] = None) -> Dict[str, Any]:
    return await http_execute("browser_server", "youtube_voice_control", {
        "voice_command": voice_command,
        "volume_level": volume_level
    })

@mcp.tool()
async def youtube_play_trending() -> Dict[str, Any]:
    return await http_execute("browser_server", "youtube_play_trending", {})

@mcp.tool()
async def browser_automation(user_request: str, user_auth_token: Optional[str] = None) -> Dict[str, Any]:
    return await http_execute("browser_server", "browser_automation", {
        "user_request": user_request,
        "user_auth_token": user_auth_token
    })

@mcp.tool()
async def open_website(user_request: str, user_auth_token: Optional[str] = None) -> Dict[str, Any]:
    return await http_execute("browser_server", "open_website", {
        "user_request": user_request,
        "user_auth_token": user_auth_token
    })

@mcp.tool()
async def search_web(user_request: str, user_auth_token: Optional[str] = None) -> Dict[str, Any]:
    return await http_execute("browser_server", "search_web", {
        "user_request": user_request,
        "user_auth_token": user_auth_token
    })

@mcp.tool()
async def play_media(user_request: str, user_auth_token: Optional[str] = None) -> Dict[str, Any]:
    return await http_execute("browser_server", "play_media", {
        "user_request": user_request,
        "user_auth_token": user_auth_token
    })

@mcp.tool()
async def shop_online(user_request: str, user_auth_token: Optional[str] = None) -> Dict[str, Any]:
    return await http_execute("browser_server", "shop_online", {
        "user_request": user_request,
        "user_auth_token": user_auth_token
    })

@mcp.tool()
async def navigate_maps(user_request: str, user_auth_token: Optional[str] = None) -> Dict[str, Any]:
    return await http_execute("browser_server", "navigate_maps", {
        "user_request": user_request,
        "user_auth_token": user_auth_token
    })

@mcp.tool()
async def access_web_apps(user_request: str, user_auth_token: Optional[str] = None) -> Dict[str, Any]:
    return await http_execute("browser_server", "access_web_apps", {
        "user_request": user_request,
        "user_auth_token": user_auth_token
    })

# ===================== New Browser Automation Tools ==================
@mcp.tool()
async def play_youtube_video(query: str, wait_time: Optional[int] = 3000) -> Dict[str, Any]:
    """Play a YouTube video by searching for the query and clicking the first result"""
    return await http_execute("browser_server", "play_youtube_video", {
        "query": query,
        "wait_time": wait_time
    })

@mcp.tool()
async def browser_navigate(url: str, wait_time: Optional[int] = 2000) -> Dict[str, Any]:
    """Navigate to a specific URL with configurable wait time"""
    return await http_execute("browser_server", "browser_navigate", {
        "url": url,
        "wait_time": wait_time
    })

@mcp.tool()
async def browser_type(selector: str, text: str, wait_time: Optional[int] = 1000) -> Dict[str, Any]:
    """Type text into a specific element using CSS selector"""
    return await http_execute("browser_server", "browser_type", {
        "selector": selector,
        "text": text,
        "wait_time": wait_time
    })

@mcp.tool()
async def browser_click(selector: str, wait_time: Optional[int] = 2000, force: Optional[bool] = False) -> Dict[str, Any]:
    """Click on a specific element using CSS selector"""
    return await http_execute("browser_server", "browser_click", {
        "selector": selector,
        "wait_time": wait_time,
        "force": force
    })

@mcp.tool()
async def jarvis_automation(user_request: str, user_auth_token: Optional[str] = None) -> Dict[str, Any]:
    """Execute Jarvis automation for complex multi-step tasks"""
    return await http_execute("jarvis_automation_server", "jarvis_automation", {
        "user_request": user_request,
        "user_auth_token": user_auth_token
    })

@mcp.tool()
async def set_daily_schedule(time_str: str, message: str, user_id: str = "default", days_of_week: Optional[List[int]] = None) -> Dict[str, Any]:
    return await http_execute("reminder_server", "set_daily_schedule", {
        "time_str": time_str,
        "message": message,
        "user_id": user_id,
        "days_of_week": days_of_week
    })

@mcp.tool()
async def set_alarm(time_str: str, message: str, user_id: str = "default", repeat_daily: bool = True) -> Dict[str, Any]:
    return await http_execute("reminder_server", "set_alarm", {
        "time_str": time_str,
        "message": message,
        "user_id": user_id,
        "repeat_daily": repeat_daily
    })

@mcp.tool()
async def set_reminder(time_str: str, message: str, user_id: str = "default") -> Dict[str, Any]:
    return await http_execute("reminder_server", "set_reminder", {
        "time_str": time_str,
        "message": message,
        "user_id": user_id
    })

@mcp.tool()
async def read_file(path: str) -> Dict[str, Any]:
    return await http_execute("file_access_server", "read_file", {
        "path": path
    })

@mcp.tool()
async def write_file(path: str, content: str, append: bool = False) -> Dict[str, Any]:
    return await http_execute("file_access_server", "write_file", {
        "path": path,
        "content": content,
        "append": append
    })

@mcp.tool()
async def create_file(filename: str, content: str) -> Dict[str, Any]:
    return await http_execute("file_access_server", "create_file", {
        "filename": filename,
        "content": content
    })

@mcp.tool()
async def update_file(path: str, content: str, line_number: Optional[int] = None) -> Dict[str, Any]:
    return await http_execute("file_access_server", "update_file", {
        "path": path,
        "content": content,
        "line_number": line_number
    })

@mcp.tool()
async def search_file(path: str, search_term: str) -> Dict[str, Any]:
    return await http_execute("file_access_server", "search_file", {
        "path": path,
        "search_term": search_term
    })

@mcp.tool()
async def web_search(query: str) -> Dict[str, Any]:
    return await http_execute("web_search_server", "search", {
        "query": query
    })

@mcp.tool()
async def open_url(url: str) -> Dict[str, Any]:
    return await http_execute("browser_server", "open_url", {
        "url": url
    })

@mcp.tool()
async def send_email(to: str, subject: str, body: str) -> Dict[str, Any]:
    return await http_execute("gmail_server", "send_email", {
        "to": to,
        "subject": subject,
        "body": body
    })

@mcp.tool()
async def create_event(
    user_auth_token: str,
    summary: str,
    start_time: str,
    duration_hours: float = 1.0,
    description: str = "",
    all_day: bool = False
) -> Dict[str, Any]:
    return await http_execute("google_calendar_server", "create_event", {
        "user_auth_token": user_auth_token,
        "summary": summary,
        "start_time": start_time,
        "duration_hours": duration_hours,
        "description": description,
        "all_day": all_day
    })

@mcp.tool()
async def list_events(user_auth_token: str, time_min: str = None, time_max: str = None, max_results: int = 10) -> Dict[str, Any]:
    return await http_execute("google_calendar_server", "list_events", {
        "user_auth_token": user_auth_token,
        "time_min": time_min,
        "time_max": time_max,
        "max_results": max_results
    })

@mcp.tool()
async def update_event(user_auth_token: str, event_id: str, summary: str = None, description: str = None, time_str: str = None) -> Dict[str, Any]:
    return await http_execute("google_calendar_server", "update_event", {
        "user_auth_token": user_auth_token,
        "event_id": event_id,
        "summary": summary,
        "description": description,
        "time_str": time_str
    })

@mcp.tool()
async def delete_event(user_auth_token: str, event_id: str) -> Dict[str, Any]:
    return await http_execute("google_calendar_server", "delete_event", {
        "user_auth_token": user_auth_token,
        "event_id": event_id
    })

@mcp.tool()
async def shell_command(command: str) -> Dict[str, Any]:
    return await http_execute("shell_server", "shell_command", {
        "command": command
    })

@mcp.tool()
async def run_automation(automation_type: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
    return await http_execute("automation_server", "run_automation", {
        "automation_type": automation_type,
        "parameters": parameters
    })

# Health check tool
@mcp.tool()
async def health_check() -> Dict[str, Any]:
    health_status = {}
    for server_name, url in SERVER_URLS.items():
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{url}/health")
                health_status[server_name] = {
                    "status": "healthy" if response.status_code == 200 else "unhealthy",
                    "status_code": response.status_code,
                }
        except Exception as e:
            health_status[server_name] = {"status": "unreachable", "error": str(e)}
    return {"services": health_status, "gateway": "healthy"}

# Add health tool
@mcp.tool()
async def health() -> Dict[str, Any]:
    return {"status": "healthy", "gateway": "synapse-mcp-gateway", "version": "1.0.0"}

# === FastAPI app (module level) ===
app = FastAPI(
    title="Synapse MCP Gateway",
    description="MCP Gateway that bridges JSON-RPC calls to REST microservices",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Initialize tool registry
tool_registry = MCPToolRegistry()

@app.get("/health")
async def gateway_health():
    return {"status": "healthy", "gateway": "synapse-mcp-gateway", "version": "1.0.0"}

@app.get("/")
async def root():
    tools = tool_registry.list_tools()
    return {
        "message": "Synapse MCP Gateway is running",
        "tools": len(tools),
        "docs": "/docs",
        "openapi": "/openapi.json",
        "tools_list": "/tools",
    }

@app.get("/tools")
async def list_tools():
    """List all available MCP tools with their schemas"""
    tools = tool_registry.list_tools()
    return {"tools": [tool.model_dump() for tool in tools], "count": len(tools)}

@app.get("/tools/{tool_name}")
async def get_tool_schema(tool_name: str):
    """Get detailed schema for a specific tool"""
    tool = tool_registry.get_tool(tool_name)
    if not tool:
        raise HTTPException(status_code=404, detail=f"Tool '{tool_name}' not found")
    return tool.model_dump()

@app.post("/tools/{tool_name}/call")
async def call_tool(tool_name: str, arguments: dict):
    """Call a specific tool with arguments"""
    tool = tool_registry.get_tool(tool_name)
    if not tool:
        raise HTTPException(status_code=404, detail=f"Tool '{tool_name}' not found")

    validation_result = tool.validate_input(arguments)
    if not validation_result["valid"]:
        raise HTTPException(status_code=400, detail=f"Invalid arguments: {validation_result['error']}")

    server_mapping = {
        "get_weather": ("weather_server", "get_weather"),
        "open_url": ("browser_server", "open_url"),
        "web_search": ("web_search_server", "web_search"),
        "send_email": ("gmail_server", "send_email"),
        "create_event": ("google_calendar_server", "create_event_from_request"),
        "list_events": ("google_calendar_server", "list_events"),
        "update_event": ("google_calendar_server", "update_event"),
        "delete_event": ("google_calendar_server", "delete_event"),
        "set_reminder": ("reminder_server", "set_reminder"),
        "file_operation": ("file_access_server", "file_operation"),
        "shell_command": ("shell_server", "shell_command"),
        "youtube_search_and_play": ("browser_server", "youtube_search_and_play"),
        "youtube_voice_control": ("browser_server", "youtube_voice_control"),
        "youtube_play_trending": ("browser_server", "youtube_play_trending"),
        "browser_automation": ("browser_server", "browser_automation"),
        "open_website": ("browser_server", "open_website"),
        "search_web": ("browser_server", "search_web"),
        "play_media": ("browser_server", "play_media"),
        "shop_online": ("browser_server", "shop_online"),
        "navigate_maps": ("browser_server", "navigate_maps"),
        "access_web_apps": ("browser_server", "access_web_apps"),
        "jarvis_automation": ("jarvis_automation_server", "jarvis_automation"),
        "set_daily_schedule": ("automation_server", "set_daily_schedule"),
        "set_alarm": ("automation_server", "set_alarm"),
        # New browser automation tools
        "play_youtube_video": ("browser_server", "play_youtube_video"),
        "browser_navigate": ("browser_server", "browser_navigate"),
        "browser_type": ("browser_server", "browser_type"),
        "browser_click": ("browser_server", "browser_click"),
    }

    if tool_name not in server_mapping:
        raise HTTPException(status_code=404, detail=f"Tool '{tool_name}' not found in server mapping")

    server_name, endpoint = server_mapping[tool_name]
    try:
        if tool_name == "create_event":
            calendar_request = arguments.get("calendar_request", "")
            original_text = arguments.get("original_text", "")
            if calendar_request:
                transformed_args = {
                    "user_auth_token": arguments.get("user_auth_token", ""),
                    "calendar_request": calendar_request,
                }
                result = await http_execute(server_name, endpoint, transformed_args)
            elif original_text:
                transformed_args = {
                    "user_auth_token": arguments.get("user_auth_token", ""),
                    "calendar_request": original_text,
                }
                result = await http_execute(server_name, endpoint, transformed_args)
            else:
                result = await http_execute(server_name, endpoint, arguments)
        elif tool_name in ["browser_automation", "open_website", "search_web", "play_media", "shop_online", "navigate_maps", "access_web_apps"]:
            # Pass user_request and user_auth_token directly
            transformed_args = {
                "user_request": arguments.get("user_request", ""),
                "user_auth_token": arguments.get("user_auth_token")
            }
            result = await http_execute(server_name, endpoint, transformed_args)
        else:
            result = await http_execute(server_name, endpoint, arguments)
        return {"result": result, "error": None}
    except Exception as e:
        return {"result": None, "error": str(e)}

@app.get("/openapi.json")
async def get_openapi_schema():
    """Get OpenAPI schema for all tools"""
    return get_openapi(
        title="Synapse MCP Gateway",
        version="1.0.0",
        description="MCP Gateway that bridges JSON-RPC calls to REST microservices",
        routes=app.routes,
    )

@app.post("/jsonrpc")
async def handle_jsonrpc(request: dict):
    """Handle JSON-RPC requests (tools/list, tools/call)"""
    try:
        method = request.get("method")
        params = request.get("params", {})
        request_id = request.get("id")

        if method == "tools/list":
            tools = tool_registry.list_tools()
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {"tools": [tool.model_dump() for tool in tools]},
            }

        elif method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments", {})
            if not tool_name:
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32602, "message": "Invalid params: tool name required"},
                }

            tool = tool_registry.get_tool(tool_name)
            if not tool:
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32601, "message": f"Tool '{tool_name}' not found"},
                }

            validation_result = tool.validate_input(arguments)
            if not validation_result["valid"]:
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32602, "message": f"Invalid params: {validation_result['error']}"},
                }

            try:
                server_mapping = {
                    "get_weather": ("weather_server", "get_weather"),
                    "open_url": ("browser_server", "open_url"),
                    "web_search": ("web_search_server", "web_search"),
                    "send_email": ("gmail_server", "send_email"),
                    "create_event": ("google_calendar_server", "create_event_from_request"),
                    "list_events": ("google_calendar_server", "list_events"),
                    "update_event": ("google_calendar_server", "update_event"),
                    "delete_event": ("google_calendar_server", "delete_event"),
                    "set_reminder": ("reminder_server", "set_reminder"),
                    "shell_command": ("shell_server", "shell_command"),
                    "run_automation": ("automation_server", "run_automation"),
                    "health_check": ("health_check", "health_check"),
                    "health": ("health", "health"),
                    # New browser automation tools
                    "play_youtube_video": ("browser_server", "play_youtube_video"),
                    "browser_navigate": ("browser_server", "browser_navigate"),
                    "browser_type": ("browser_server", "browser_type"),
                    "browser_click": ("browser_server", "browser_click"),
                }

                if tool_name in server_mapping:
                    server, endpoint = server_mapping[tool_name]
                    if tool_name == "create_event":
                        calendar_request = arguments.get("calendar_request", "")
                        original_text = arguments.get("original_text", "")
                        if calendar_request:
                            transformed_args = {
                                "user_auth_token": arguments.get("user_auth_token", ""),
                                "calendar_request": calendar_request,
                            }
                            result = await http_execute(server, endpoint, transformed_args)
                        elif original_text:
                            transformed_args = {
                                "user_auth_token": arguments.get("user_auth_token", ""),
                                "calendar_request": original_text,
                            }
                            result = await http_execute(server, endpoint, transformed_args)
                        else:
                            result = await http_execute(server, endpoint, arguments)
                    else:
                        result = await http_execute(server, endpoint, arguments)
                else:
                    return {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": -32601, "message": f"No server mapping found for tool '{tool_name}'"},
                    }

                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"content": [{"type": "text", "text": str(result)}]},
                }

            except Exception as e:
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32603, "message": f"Tool execution failed: {str(e)}"},
                }

        else:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": f"Method '{method}' not found"},
            }

    except Exception as e:
        return {
            "jsonrpc": "2.0",
            "id": request.get("id"),
            "error": {"code": -32603, "message": f"Internal error: {str(e)}"},
        }

# Custom OpenAPI schema generation for MCP tools
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema

    openapi_schema = get_openapi(
        title="Synapse MCP Gateway",
        version="1.0.0",
        description="MCP Gateway that bridges JSON-RPC calls to REST microservices",
        routes=app.routes,
    )

    tools = tool_registry.list_tools()
    for tool in tools:
        tool_schema = {
            "type": "object",
            "properties": tool.inputSchema.get("properties", {}),
            "required": tool.inputSchema.get("required", []),
        }
        openapi_schema.setdefault("components", {}).setdefault("schemas", {})[
            f"{tool.name}_input"
        ] = tool_schema

    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
