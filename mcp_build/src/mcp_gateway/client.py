"""
MCP Client - Client for making MCP calls to the gateway
"""
import asyncio
import json
import uuid
from typing import Dict, Any, Optional, List
import httpx
import structlog
from .schemas import MCPRequest, MCPResponse, MCPToolCall

log = structlog.get_logger(__name__)

class MCPClient:
    """MCP Client for making calls to the MCP Gateway"""
    
    def __init__(self, gateway_url: str = "http://mcp_gateway:8020"):
        self.gateway_url = gateway_url
        self.mcp_endpoint = f"{gateway_url}/mcp"
        self.timeout = 30.0
    
    async def list_tools(self) -> List[Dict[str, Any]]:
        """List all available tools"""
        request = MCPRequest(
            id=str(uuid.uuid4()),
            method="tools/list"
        )
        
        response = await self._make_request(request)
        if response.error:
            raise Exception(f"Failed to list tools: {response.error.message}")
        
        return response.result.get("tools", [])
    
    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Call a tool with arguments"""
        tool_call = MCPToolCall(name=tool_name, arguments=arguments)
        
        request = MCPRequest(
            id=str(uuid.uuid4()),
            method="tools/call",
            params=tool_call.model_dump()
        )
        
        response = await self._make_request(request)
        if response.error:
            raise Exception(f"Tool call failed: {response.error.message}")
        
        return response.result
    
    async def _make_request(self, request: MCPRequest) -> MCPResponse:
        """Make a request to the MCP gateway"""
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    self.mcp_endpoint,
                    json=request.model_dump(exclude_none=True)
                )
                response.raise_for_status()
                
                result = response.json()
                return MCPResponse(**result)
        
        except httpx.TimeoutException:
            log.error("MCP request timeout", tool_name=getattr(request.params, 'name', 'unknown'))
            raise Exception("Request timeout")
        except httpx.HTTPStatusError as e:
            log.error("MCP HTTP error", status_code=e.response.status_code, error=str(e))
            raise Exception(f"HTTP error: {e.response.status_code}")
        except Exception as e:
            log.error("MCP request failed", error=str(e))
            raise Exception(f"Request failed: {str(e)}")
    
    async def health_check(self) -> Dict[str, Any]:
        """Check health of the MCP gateway"""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.gateway_url}/health")
                response.raise_for_status()
                return response.json()
        except Exception as e:
            log.error("Health check failed", error=str(e))
            return {"status": "unhealthy", "error": str(e)}

# Convenience functions for direct tool calls
async def get_weather(location: str) -> Dict[str, Any]:
    """Get weather for a location"""
    client = MCPClient()
    return await client.call_tool("get_weather", {"location": location})

async def open_url(url: str) -> Dict[str, Any]:
    """Open a URL in browser"""
    client = MCPClient()
    return await client.call_tool("open_url", {"url": url})

async def web_search(query: str, max_results: int = 5) -> Dict[str, Any]:
    """Search the web"""
    client = MCPClient()
    return await client.call_tool("web_search", {"query": query, "max_results": max_results})

async def send_email(to: str, subject: str, body: str) -> Dict[str, Any]:
    """Send an email"""
    client = MCPClient()
    return await client.call_tool("send_email", {"to": to, "subject": subject, "body": body})

async def create_event(title: str, start_time: str, end_time: str, description: str = "") -> Dict[str, Any]:
    """Create a calendar event"""
    client = MCPClient()
    return await client.call_tool("create_event", {
        "title": title,
        "start_time": start_time,
        "end_time": end_time,
        "description": description
    })

async def set_reminder(message: str, remind_at: str) -> Dict[str, Any]:
    """Set a reminder"""
    client = MCPClient()
    return await client.call_tool("set_reminder", {"message": message, "remind_at": remind_at})

async def file_operation(operation: str, file_path: str, content: str = "") -> Dict[str, Any]:
    """Perform file operation"""
    client = MCPClient()
    return await client.call_tool("file_operation", {
        "operation": operation,
        "file_path": file_path,
        "content": content
    })

async def shell_command(command: str, timeout: int = 30) -> Dict[str, Any]:
    """Execute shell command"""
    client = MCPClient()
    return await client.call_tool("shell_command", {"command": command, "timeout": timeout})

# Global client instance
mcp_client = MCPClient()
