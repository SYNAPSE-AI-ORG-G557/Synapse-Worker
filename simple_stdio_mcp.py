#!/usr/bin/env python3
"""
Simple STDIO MCP Server for testing with Inspector
"""
import asyncio
import json
import sys
from typing import Dict, Any

class SimpleMCPServer:
    def __init__(self):
        self.tools = {
            "health_check": {
                "name": "health_check",
                "description": "Check the health of the MCP server",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            },
            "test_echo": {
                "name": "test_echo", 
                "description": "Echo back a message for testing",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "message": {
                            "type": "string",
                            "description": "Message to echo back"
                        }
                    },
                    "required": ["message"]
                }
            },
            "get_weather_mock": {
                "name": "get_weather_mock",
                "description": "Get mock weather information",
                "inputSchema": {
                    "type": "object", 
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City name"
                        },
                        "detailed": {
                            "type": "boolean",
                            "description": "Whether to return detailed weather",
                            "default": False
                        }
                    },
                    "required": ["location"]
                }
            }
        }
    
    async def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Handle MCP JSON-RPC requests"""
        method = request.get("method")
        params = request.get("params", {})
        request_id = request.get("id")
        
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": "synapse-simple-mcp",
                        "version": "1.0.0"
                    }
                }
            }
        
        elif method == "tools/list":
            return {
                "jsonrpc": "2.0", 
                "id": request_id,
                "result": {
                    "tools": list(self.tools.values())
                }
            }
        
        elif method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments", {})
            
            if tool_name == "health_check":
                result = {
                    "status": "healthy",
                    "message": "Simple MCP Server is running!",
                    "version": "1.0.0"
                }
            elif tool_name == "test_echo":
                message = arguments.get("message", "Hello!")
                result = {
                    "echo": message,
                    "timestamp": "2025-01-12",
                    "status": "success"
                }
            elif tool_name == "get_weather_mock":
                location = arguments.get("location", "Mumbai")
                detailed = arguments.get("detailed", False)
                result = {
                    "location": location,
                    "temperature": "25°C",
                    "condition": "Sunny",
                    "humidity": "60%",
                    "wind_speed": "10 km/h",
                    "status": "mock_data"
                }
                if detailed:
                    result.update({
                        "pressure": "1013 hPa",
                        "visibility": "10 km", 
                        "uv_index": "6",
                        "sunrise": "06:30",
                        "sunset": "18:30"
                    })
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {
                        "code": -32601,
                        "message": f"Tool '{tool_name}' not found"
                    }
                }
            
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(result, indent=2)
                        }
                    ]
                }
            }
        
        else:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {
                    "code": -32601,
                    "message": f"Method '{method}' not found"
                }
            }
    
    async def run(self):
        """Run the MCP server on stdio"""
        print("Starting Simple MCP Server on stdio...", file=sys.stderr)
        
        while True:
            try:
                # Read JSON-RPC request from stdin
                line = await asyncio.get_event_loop().run_in_executor(None, sys.stdin.readline)
                if not line:
                    break
                
                request = json.loads(line.strip())
                response = await self.handle_request(request)
                
                # Write response to stdout
                print(json.dumps(response))
                sys.stdout.flush()
                
            except json.JSONDecodeError:
                print("Invalid JSON received", file=sys.stderr)
            except Exception as e:
                print(f"Error: {e}", file=sys.stderr)

if __name__ == "__main__":
    server = SimpleMCPServer()
    asyncio.run(server.run())
