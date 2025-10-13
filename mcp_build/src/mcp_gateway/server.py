"""
MCP Gateway Server - FastAPI application for JSON-RPC MCP protocol
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import json
from typing import Dict, Any

from src.mcp_gateway.gateway import mcp_gateway
from src.mcp_gateway.cache import result_cache
from src.mcp_gateway.tool_registry import tool_registry

# Use global instances
cache = result_cache
gateway = mcp_gateway

# Create FastAPI app
app = FastAPI(
    title="MCP Gateway",
    description="Model Context Protocol Gateway for Synapse AI",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "mcp_gateway"}

@app.get("/tools")
async def list_tools():
    """List all available tools"""
    return {"tools": tool_registry.list_tools()}

@app.post("/mcp")
async def mcp_endpoint(request: Dict[str, Any]):
    """Main MCP JSON-RPC endpoint"""
    try:
        result = await gateway.handle_request(request)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/cache/stats")
async def cache_stats():
    """Get cache statistics"""
    return await cache.get_stats_async()

@app.delete("/cache/clear")
async def clear_cache():
    """Clear the cache"""
    cache.clear()
    return {"message": "Cache cleared"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8020)
