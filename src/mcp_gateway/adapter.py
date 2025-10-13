"""
MCP Adapter - Integrates MCP system with existing custom implementation
Provides fallback mechanism and seamless integration
"""
import asyncio
from typing import Dict, Any, Optional, Tuple
import structlog
from client import mcp_client
from cache import result_cache

log = structlog.get_logger(__name__)

class MCPAdapter:
    """Adapter that provides MCP functionality with fallback to custom implementation"""
    
    def __init__(self, enable_mcp: bool = True, enable_fallback: bool = True):
        self.enable_mcp = enable_mcp
        self.enable_fallback = enable_fallback
        self.mcp_available = False
        self._check_mcp_availability()
    
    async def _check_mcp_availability(self):
        """Check if MCP gateway is available"""
        if not self.enable_mcp:
            return
        
        try:
            health = await mcp_client.health_check()
            self.mcp_available = health.get("status") == "healthy"
            log.info("MCP availability check", available=self.mcp_available)
        except Exception as e:
            self.mcp_available = False
            log.warning("MCP gateway not available", error=str(e))
    
    async def execute_tool(self, tool_name: str, arguments: Dict[str, Any], 
                          fallback_func: Optional[callable] = None) -> Dict[str, Any]:
        """
        Execute a tool with caching, MCP first, fallback to custom implementation if needed
        
        Args:
            tool_name: Name of the tool to execute
            arguments: Tool arguments
            fallback_func: Fallback function to call if MCP fails
        
        Returns:
            Tool execution result
        """
        # Check cache first
        cached_result = result_cache.get(tool_name, arguments)
        if cached_result is not None:
            log.info("Using cached result", tool_name=tool_name)
            return cached_result
        
        # Try MCP first if available
        if self.enable_mcp and self.mcp_available:
            try:
                result = await mcp_client.call_tool(tool_name, arguments)
                log.info("Tool executed via MCP", tool_name=tool_name)
                # Cache the result
                result_cache.set(tool_name, arguments, result)
                return result
            except Exception as e:
                log.warning("MCP tool execution failed, trying fallback", 
                           tool_name=tool_name, error=str(e))
        
        # Fallback to custom implementation
        if self.enable_fallback and fallback_func:
            try:
                result = await fallback_func(**arguments)
                log.info("Tool executed via fallback", tool_name=tool_name)
                # Cache the result
                result_cache.set(tool_name, arguments, result)
                return result
            except Exception as e:
                log.error("Fallback tool execution failed", 
                         tool_name=tool_name, error=str(e))
                raise e
        else:
            raise Exception(f"No fallback available for tool: {tool_name}")
    
    async def get_weather_with_fallback(self, location: str, 
                                      custom_weather_func: Optional[callable] = None) -> Dict[str, Any]:
        """Get weather with MCP and fallback to custom implementation"""
        return await self.execute_tool(
            "get_weather", 
            {"location": location},
            custom_weather_func
        )
    
    async def open_url_with_fallback(self, url: str, 
                                   custom_browser_func: Optional[callable] = None) -> Dict[str, Any]:
        """Open URL with MCP and fallback to custom implementation"""
        return await self.execute_tool(
            "open_url", 
            {"url": url},
            custom_browser_func
        )
    
    async def web_search_with_fallback(self, query: str, max_results: int = 5,
                                     custom_search_func: Optional[callable] = None) -> Dict[str, Any]:
        """Web search with MCP and fallback to custom implementation"""
        return await self.execute_tool(
            "web_search", 
            {"query": query, "max_results": max_results},
            custom_search_func
        )
    
    async def send_email_with_fallback(self, to: str, subject: str, body: str,
                                     custom_email_func: Optional[callable] = None) -> Dict[str, Any]:
        """Send email with MCP and fallback to custom implementation"""
        return await self.execute_tool(
            "send_email", 
            {"to": to, "subject": subject, "body": body},
            custom_email_func
        )
    
    async def create_event_with_fallback(self, user_auth_token: str, summary: str, start_time: str, 
                                       duration_hours: float = 1.0, description: str = "", all_day: bool = False,
                                       custom_calendar_func: Optional[callable] = None) -> Dict[str, Any]:
        """Create calendar event with MCP and fallback to custom implementation"""
        return await self.execute_tool(
            "create_event", 
            {
                "user_auth_token": user_auth_token, 
                "summary": summary, 
                "start_time": start_time, 
                "duration_hours": duration_hours,
                "description": description,
                "all_day": all_day
            },
            custom_calendar_func
        )
    
    async def list_events_with_fallback(self, user_auth_token: str, time_min: str = None, time_max: str = None, 
                                      max_results: int = 10,
                                      custom_calendar_func: Optional[callable] = None) -> Dict[str, Any]:
        """List calendar events with MCP and fallback to custom implementation"""
        return await self.execute_tool(
            "list_events", 
            {"user_auth_token": user_auth_token, "time_min": time_min, "time_max": time_max, "max_results": max_results},
            custom_calendar_func
        )
    
    async def update_event_with_fallback(self, user_auth_token: str, event_id: str, summary: str = None, 
                                       description: str = None, time_str: str = None,
                                       custom_calendar_func: Optional[callable] = None) -> Dict[str, Any]:
        """Update calendar event with MCP and fallback to custom implementation"""
        return await self.execute_tool(
            "update_event", 
            {"user_auth_token": user_auth_token, "event_id": event_id, "summary": summary, "description": description, "time_str": time_str},
            custom_calendar_func
        )
    
    async def delete_event_with_fallback(self, user_auth_token: str, event_id: str,
                                       custom_calendar_func: Optional[callable] = None) -> Dict[str, Any]:
        """Delete calendar event with MCP and fallback to custom implementation"""
        return await self.execute_tool(
            "delete_event", 
            {"user_auth_token": user_auth_token, "event_id": event_id},
            custom_calendar_func
        )
    
    async def set_reminder_with_fallback(self, message: str, remind_at: str,
                                       custom_reminder_func: Optional[callable] = None) -> Dict[str, Any]:
        """Set reminder with MCP and fallback to custom implementation"""
        return await self.execute_tool(
            "set_reminder", 
            {"message": message, "remind_at": remind_at},
            custom_reminder_func
        )
    
    async def file_operation_with_fallback(self, operation: str, file_path: str, content: str = "",
                                         custom_file_func: Optional[callable] = None) -> Dict[str, Any]:
        """File operation with MCP and fallback to custom implementation"""
        return await self.execute_tool(
            "file_operation", 
            {"operation": operation, "file_path": file_path, "content": content},
            custom_file_func
        )
    
    async def create_file_with_fallback(self, filename: str, content: str,
                                      custom_file_func: Optional[callable] = None) -> Dict[str, Any]:
        """Create file with MCP and fallback to custom implementation"""
        return await self.execute_tool(
            "create_file", 
            {"filename": filename, "content": content},
            custom_file_func
        )
    
    async def shell_command_with_fallback(self, command: str, timeout: int = 30,
                                        custom_shell_func: Optional[callable] = None) -> Dict[str, Any]:
        """Shell command with MCP and fallback to custom implementation"""
        return await self.execute_tool(
            "shell_command", 
            {"command": command, "timeout": timeout},
            custom_shell_func
        )
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return result_cache.get_stats()
    
    def clear_cache(self, tool_name: Optional[str] = None):
        """Clear cache entries"""
        result_cache.clear(tool_name)
    
    async def health_check(self) -> Dict[str, Any]:
        """Get health status of both MCP and fallback systems"""
        health_status = {
            "mcp_enabled": self.enable_mcp,
            "fallback_enabled": self.enable_fallback,
            "mcp_available": self.mcp_available,
            "cache_stats": self.get_cache_stats()
        }
        
        if self.enable_mcp:
            try:
                mcp_health = await mcp_client.health_check()
                health_status["mcp_health"] = mcp_health
            except Exception as e:
                health_status["mcp_health"] = {"status": "unhealthy", "error": str(e)}
        
        return health_status

# Global adapter instance
mcp_adapter = MCPAdapter()
