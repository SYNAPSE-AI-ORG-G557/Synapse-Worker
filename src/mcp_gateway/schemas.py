"""
JSON Schema definitions for MCP tools
"""
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from enum import Enum

class ToolType(str, Enum):
    FUNCTION = "function"
    RESOURCE = "resource"

class ParameterType(str, Enum):
    STRING = "string"
    NUMBER = "number"
    BOOLEAN = "boolean"
    OBJECT = "object"
    ARRAY = "array"

class ParameterSchema(BaseModel):
    type: ParameterType
    description: str
    required: bool = False
    default: Optional[Any] = None
    enum: Optional[List[str]] = None
    properties: Optional[Dict[str, 'ParameterSchema']] = None
    items: Optional['ParameterSchema'] = None

class ToolSchema(BaseModel):
    name: str
    description: str
    inputSchema: Dict[str, Any]
    examples: List[Dict[str, Any]] = Field(default_factory=list)

class MCPTool(BaseModel):
    name: str
    description: str
    inputSchema: Dict[str, Any]
    examples: List[Dict[str, Any]] = Field(default_factory=list)
    
    def validate_input(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate input data against the tool's schema"""
        import jsonschema
        try:
            jsonschema.validate(input_data, self.inputSchema)
            return {"valid": True, "data": input_data}
        except jsonschema.ValidationError as e:
            return {"valid": False, "error": str(e), "path": list(e.absolute_path)}
        except Exception as e:
            return {"valid": False, "error": f"Schema validation error: {str(e)}"}

class MCPToolCall(BaseModel):
    name: str
    arguments: Dict[str, Any]

class MCPToolResult(BaseModel):
    content: List[Dict[str, Any]]
    isError: bool = False

class MCPError(BaseModel):
    code: int
    message: str
    data: Optional[Dict[str, Any]] = None

class MCPResponse(BaseModel):
    jsonrpc: str = "2.0"
    id: Optional[str] = None
    result: Optional[Any] = None
    error: Optional[MCPError] = None

class MCPRequest(BaseModel):
    jsonrpc: str = "2.0"
    id: Optional[str] = None
    method: str
    params: Optional[Dict[str, Any]] = None
