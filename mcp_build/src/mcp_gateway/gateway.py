"""
MCP Gateway/Adapter - Maps MCP JSON-RPC calls to REST endpoints
"""
import asyncio
import json
import uuid
from typing import Dict, Any, Optional, List
import httpx
import structlog
from .schemas import MCPRequest, MCPResponse, MCPError, MCPToolCall, MCPToolResult
from .tool_registry import tool_registry
from .cache import result_cache

log = structlog.get_logger(__name__)

class MCPGateway:
    """MCP Gateway that maps JSON-RPC calls to REST endpoints"""
    
    def __init__(self):
        self.tool_endpoints = {
            "get_weather": "http://weather_server:8006/execute/get_weather",
            "open_url": "http://browser_server:8005/execute/open_url",
            "web_search": "http://web_search_server:8007/execute/search",
            "send_email": "http://gmail_server:8008/execute/send_email",
            "create_event": "http://google_calendar_server:8009/execute/create_event",
            "set_reminder": "http://reminder_server:8010/execute/set_reminder",
            "file_operation": "http://file_access_server:8011/execute/file_operation",
            "shell_command": "http://shell_server:8012/execute/shell_command",
        }
        
        # Fallback to custom implementation endpoints
        self.fallback_endpoints = {
            "get_weather": "http://weather_server:8006/execute/get_weather",
            "open_url": "http://browser_server:8005/execute/open_url",
            "web_search": "http://web_search_server:8007/execute/search",
            "send_email": "http://gmail_server:8008/execute/send_email",
            "create_event": "http://google_calendar_server:8009/execute/create_event",
            "set_reminder": "http://reminder_server:8010/execute/set_reminder",
            "file_operation": "http://file_access_server:8011/execute/file_operation",
            "shell_command": "http://shell_server:8012/execute/shell_command",
        }
    
    async def handle_request(self, request: MCPRequest) -> MCPResponse:
        """Handle MCP JSON-RPC request"""
        try:
            if request.method == "tools/list":
                return await self._handle_tools_list(request)
            elif request.method == "tools/call":
                return await self._handle_tools_call(request)
            else:
                return MCPResponse(
                    id=request.id,
                    error=MCPError(
                        code=-32601,
                        message=f"Method not found: {request.method}"
                    )
                )
        except Exception as e:
            log.error("Error handling MCP request", error=str(e), method=request.method)
            return MCPResponse(
                id=request.id,
                error=MCPError(
                    code=-32603,
                    message="Internal error",
                    data={"error": str(e)}
                )
            )
    
    async def _handle_tools_list(self, request: MCPRequest) -> MCPResponse:
        """Handle tools/list request"""
        tools = tool_registry.list_tools()
        return MCPResponse(
            id=request.id,
            result={
                "tools": [tool.model_dump() for tool in tools]
            }
        )
    
    async def _handle_tools_call(self, request: MCPRequest) -> MCPResponse:
        """Handle tools/call request"""
        if not request.params:
            return MCPResponse(
                id=request.id,
                error=MCPError(
                    code=-32602,
                    message="Invalid params"
                )
            )
        
        tool_call = MCPToolCall(**request.params)
        
        # Check if tool exists
        if not tool_registry.tool_exists(tool_call.name):
            return MCPResponse(
                id=request.id,
                error=MCPError(
                    code=-32601,
                    message=f"Tool not found: {tool_call.name}"
                )
            )
        
        # Check cache first
        cached_result = result_cache.get(tool_call.name, tool_call.arguments)
        if cached_result is not None:
            log.info("Using cached result", tool_name=tool_call.name)
            return MCPResponse(
                id=request.id,
                result=cached_result
            )
        
        # Execute tool call
        try:
            result = await self._execute_tool_call(tool_call)
            
            # Cache the result
            result_cache.set(tool_call.name, tool_call.arguments, result)
            
            return MCPResponse(
                id=request.id,
                result=result
            )
        except Exception as e:
            log.error("Tool execution failed", tool_name=tool_call.name, error=str(e))
            return MCPResponse(
                id=request.id,
                error=MCPError(
                    code=-32603,
                    message="Tool execution failed",
                    data={"error": str(e)}
                )
            )
    
    async def _execute_tool_call(self, tool_call: MCPToolCall) -> Dict[str, Any]:
        """Execute a tool call via REST endpoint"""
        endpoint = self.tool_endpoints.get(tool_call.name)
        if not endpoint:
            raise ValueError(f"No endpoint configured for tool: {tool_call.name}")
        
        # Try MCP endpoint first, fallback to custom if needed
        try:
            result = await self._call_rest_endpoint(endpoint, tool_call.arguments)
            log.info("Tool executed successfully via MCP endpoint", 
                    tool_name=tool_call.name, endpoint=endpoint)
            return result
        except Exception as e:
            log.warning("MCP endpoint failed, trying fallback", 
                       tool_name=tool_call.name, error=str(e))
            
            # Try fallback endpoint
            fallback_endpoint = self.fallback_endpoints.get(tool_call.name)
            if fallback_endpoint and fallback_endpoint != endpoint:
                result = await self._call_rest_endpoint(fallback_endpoint, tool_call.arguments)
                log.info("Tool executed successfully via fallback endpoint", 
                        tool_name=tool_call.name, endpoint=fallback_endpoint)
                return result
            else:
                raise e
    
    async def _call_rest_endpoint(self, endpoint: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Call REST endpoint with arguments"""
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(endpoint, json=arguments)
            response.raise_for_status()
            return response.json()
    
    async def health_check(self) -> Dict[str, Any]:
        """Check health of all tool endpoints"""
        health_status = {}
        
        for tool_name, endpoint in self.tool_endpoints.items():
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    # Try a simple health check or ping
                    response = await client.get(endpoint.replace("/execute/", "/health"))
                    health_status[tool_name] = {
                        "status": "healthy" if response.status_code == 200 else "unhealthy",
                        "endpoint": endpoint,
                        "response_time_ms": response.elapsed.total_seconds() * 1000
                    }
            except Exception as e:
                health_status[tool_name] = {
                    "status": "unhealthy",
                    "endpoint": endpoint,
                    "error": str(e)
                }
        
        return health_status

# Global gateway instance
mcp_gateway = MCPGateway()
