"""
MCP Tool Registry - Defines all available tools with their schemas
"""
from typing import Dict, List, Any
from .schemas import MCPTool, ToolSchema, ParameterSchema, ParameterType

class MCPToolRegistry:
    """Registry of all MCP tools with their schemas and endpoints"""
    
    def __init__(self):
        self.tools: Dict[str, MCPTool] = {}
        self._register_tools()
    
    def _register_tools(self):
        """Register all available MCP tools"""
        
        # Weather Tool
        self.tools["get_weather"] = MCPTool(
            name="get_weather",
            description="Get current weather information for a location",
            inputSchema={
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name or location to get weather for"
                    }
                },
                "required": ["location"]
            },
            examples=[
                {
                    "name": "Get weather for London",
                    "arguments": {"location": "London"}
                },
                {
                    "name": "Get weather for Mumbai",
                    "arguments": {"location": "Mumbai"}
                }
            ]
        )
        
        # Browser Tool
        self.tools["open_url"] = MCPTool(
            name="open_url",
            description="Open a URL in the browser",
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "URL to open in the browser"
                    }
                },
                "required": ["url"]
            },
            examples=[
                {
                    "name": "Open YouTube",
                    "arguments": {"url": "https://www.youtube.com"}
                },
                {
                    "name": "Open Google",
                    "arguments": {"url": "https://www.google.com"}
                }
            ]
        )
        
        # Web Search Tool
        self.tools["web_search"] = MCPTool(
            name="web_search",
            description="Search the web for information",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    },
                    "max_results": {
                        "type": "number",
                        "description": "Maximum number of results to return",
                        "default": 5
                    }
                },
                "required": ["query"]
            },
            examples=[
                {
                    "name": "Search for AI news",
                    "arguments": {"query": "latest AI news", "max_results": 5}
                }
            ]
        )
        
        # Gmail Tool
        self.tools["send_email"] = MCPTool(
            name="send_email",
            description="Send an email",
            inputSchema={
                "type": "object",
                "properties": {
                    "to": {
                        "type": "string",
                        "description": "Recipient email address"
                    },
                    "subject": {
                        "type": "string",
                        "description": "Email subject"
                    },
                    "body": {
                        "type": "string",
                        "description": "Email body content"
                    }
                },
                "required": ["to", "subject", "body"]
            },
            examples=[
                {
                    "name": "Send meeting reminder",
                    "arguments": {
                        "to": "colleague@example.com",
                        "subject": "Meeting Reminder",
                        "body": "Don't forget about our meeting tomorrow at 3 PM"
                    }
                }
            ]
        )
        
        # Calendar Tool
        self.tools["create_event"] = MCPTool(
            name="create_event",
            description="Create a calendar event",
            inputSchema={
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Event title"
                    },
                    "start_time": {
                        "type": "string",
                        "description": "Event start time (ISO format)"
                    },
                    "end_time": {
                        "type": "string",
                        "description": "Event end time (ISO format)"
                    },
                    "description": {
                        "type": "string",
                        "description": "Event description"
                    }
                },
                "required": ["title", "start_time", "end_time"]
            },
            examples=[
                {
                    "name": "Create meeting",
                    "arguments": {
                        "title": "Team Meeting",
                        "start_time": "2024-01-15T14:00:00Z",
                        "end_time": "2024-01-15T15:00:00Z",
                        "description": "Weekly team sync"
                    }
                }
            ]
        )
        
        # Reminder Tool
        self.tools["set_reminder"] = MCPTool(
            name="set_reminder",
            description="Set a reminder",
            inputSchema={
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "Reminder message"
                    },
                    "remind_at": {
                        "type": "string",
                        "description": "When to remind (ISO format or relative time)"
                    }
                },
                "required": ["message", "remind_at"]
            },
            examples=[
                {
                    "name": "Set reminder for meeting",
                    "arguments": {
                        "message": "Call mom",
                        "remind_at": "2024-01-15T18:00:00Z"
                    }
                }
            ]
        )
        
        # File Operations Tool
        self.tools["file_operation"] = MCPTool(
            name="file_operation",
            description="Perform file operations (read, write, create)",
            inputSchema={
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["read", "write", "create", "delete"],
                        "description": "Type of file operation"
                    },
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file"
                    },
                    "content": {
                        "type": "string",
                        "description": "Content to write (for write/create operations)"
                    }
                },
                "required": ["operation", "file_path"]
            },
            examples=[
                {
                    "name": "Create a file",
                    "arguments": {
                        "operation": "create",
                        "file_path": "notes.txt",
                        "content": "Hello, World!"
                    }
                }
            ]
        )
        
        # Shell Command Tool
        self.tools["shell_command"] = MCPTool(
            name="shell_command",
            description="Execute shell commands",
            inputSchema={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute"
                    },
                    "timeout": {
                        "type": "number",
                        "description": "Command timeout in seconds",
                        "default": 30
                    }
                },
                "required": ["command"]
            },
            examples=[
                {
                    "name": "List files",
                    "arguments": {"command": "ls -la"}
                }
            ]
        )
    
    def get_tool(self, name: str) -> MCPTool:
        """Get a tool by name"""
        return self.tools.get(name)
    
    def list_tools(self) -> List[MCPTool]:
        """List all available tools"""
        return list(self.tools.values())
    
    def get_tool_names(self) -> List[str]:
        """Get list of all tool names"""
        return list(self.tools.keys())
    
    def tool_exists(self, name: str) -> bool:
        """Check if a tool exists"""
        return name in self.tools

# Global registry instance
tool_registry = MCPToolRegistry()
