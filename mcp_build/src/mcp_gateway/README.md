# MCP Gateway System

A robust Model Context Protocol (MCP) Gateway/Adapter system that provides standardized tool access with fallback mechanisms and result caching.

## Features

### ✅ Phase A - Platform Hardening & Interoperability

- **JSON Schema/OpenAPI**: Complete schemas for all tools with input/output definitions and examples
- **MCP Gateway/Adapter**: JSON-RPC interface that maps `tools/list` & `tools/call` to REST endpoints
- **Result Cache**: TTL-based caching with deduplication for deterministic calls (weather, search)
- **Fallback Mechanism**: Seamless fallback to existing custom implementation
- **Health Monitoring**: Comprehensive health checks for all tool endpoints

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │    │   MCP Gateway   │    │   Tool Servers  │
│                 │    │                 │    │                 │
│  ┌───────────┐  │    │  ┌───────────┐  │    │  ┌───────────┐  │
│  │ MCP Client│  │◄──►│  │JSON-RPC   │  │◄──►│  │ Weather   │  │
│  └───────────┘  │    │  │ Server    │  │    │  │ Server    │  │
│                 │    │  └───────────┘  │    │  └───────────┘  │
│                 │    │  ┌───────────┐  │    │  ┌───────────┐  │
│                 │    │  │   Cache   │  │    │  │ Browser   │  │
│                 │    │  │  Manager  │  │    │  │ Server    │  │
│                 │    │  └───────────┘  │    │  └───────────┘  │
│                 │    │  ┌───────────┐  │    │  ┌───────────┐  │
│                 │    │  │  Adapter  │  │    │  │ Web Search│  │
│                 │    │  │           │  │    │  │ Server    │  │
│                 │    │  └───────────┘  │    │  └───────────┘  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## Components

### 1. MCP Gateway (`gateway.py`)
- Handles JSON-RPC requests (`tools/list`, `tools/call`)
- Maps MCP calls to REST endpoints
- Provides fallback to custom implementation
- Health monitoring for all tool endpoints

### 2. Tool Registry (`tool_registry.py`)
- Central registry of all available tools
- JSON schemas for each tool
- Input/output validation
- Example usage patterns

### 3. Result Cache (`cache.py`)
- TTL-based caching with deduplication
- Tool-specific cache policies
- Automatic cleanup of expired entries
- Cache statistics and monitoring

### 4. MCP Server (`server.py`)
- FastAPI server exposing JSON-RPC interface
- REST endpoints for direct tool access
- Health check endpoints
- Cache management endpoints

### 5. MCP Client (`client.py`)
- Client for making MCP calls
- Convenience functions for each tool
- Error handling and retry logic
- Health check functionality

### 6. MCP Adapter (`adapter.py`)
- Integration layer with existing system
- Fallback mechanism to custom implementation
- Seamless switching between MCP and custom
- Health status monitoring

## Available Tools

| Tool | Description | Cache TTL | Endpoint |
|------|-------------|-----------|----------|
| `get_weather` | Get weather information | 5 minutes | `/execute/get_weather` |
| `open_url` | Open URL in browser | No cache | `/execute/open_url` |
| `web_search` | Search the web | 10 minutes | `/execute/search` |
| `send_email` | Send email | No cache | `/execute/send_email` |
| `create_event` | Create calendar event | No cache | `/execute/create_event` |
| `set_reminder` | Set reminder | No cache | `/execute/set_reminder` |
| `file_operation` | File operations | 1 minute | `/execute/file_operation` |
| `shell_command` | Execute shell command | No cache | `/execute/shell_command` |

## Usage

### JSON-RPC Interface

```bash
# List all available tools
curl -X POST http://localhost:8020/mcp \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": "1",
    "method": "tools/list"
  }'

# Call a tool
curl -X POST http://localhost:8020/mcp \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": "2",
    "method": "tools/call",
    "params": {
      "name": "get_weather",
      "arguments": {
        "location": "London"
      }
    }
  }'
```

### REST Interface

```bash
# List tools
curl http://localhost:8020/tools

# Call tool directly
curl -X POST http://localhost:8020/tools/get_weather \
  -H "Content-Type: application/json" \
  -d '{"location": "London"}'

# Health check
curl http://localhost:8020/health

# Cache statistics
curl http://localhost:8020/cache/stats

# Clear cache
curl -X DELETE http://localhost:8020/cache?tool_name=get_weather
```

### Python Client

```python
from src.mcp_gateway.client import mcp_client

# List tools
tools = await mcp_client.list_tools()

# Call tool
result = await mcp_client.call_tool("get_weather", {"location": "London"})

# Health check
health = await mcp_client.health_check()
```

### Integration with Existing System

```python
from src.mcp_gateway.adapter import mcp_adapter

# Use MCP with fallback
result = await mcp_adapter.get_weather_with_fallback(
    location="London",
    custom_weather_func=my_custom_weather_function
)
```

## Configuration

### Environment Variables

```bash
# MCP Gateway
MCP_GATEWAY_URL=http://mcp_gateway:8020
MCP_ENABLED=true
FALLBACK_ENABLED=true

# Cache Settings
DEFAULT_CACHE_TTL=300
WEATHER_CACHE_TTL=300
SEARCH_CACHE_TTL=600
```

### Docker Compose

```yaml
services:
  mcp-gateway:
    build:
      context: ../Synapse-Worker
      dockerfile: Dockerfile.mcp
    ports:
      - "8020:8020"
    environment:
      - PYTHONPATH=/app/src
    depends_on:
      - weather_server
      - browser_server
      # ... other services
```

## Benefits

### 1. **Standardization**
- Consistent JSON-RPC interface for all tools
- Standardized error handling and response format
- OpenAPI documentation for all endpoints

### 2. **Reliability**
- Fallback mechanism ensures system continues working
- Health monitoring for all components
- Automatic retry and error recovery

### 3. **Performance**
- Result caching reduces redundant API calls
- Deduplication prevents duplicate requests
- TTL-based cache expiration

### 4. **Maintainability**
- Centralized tool registry
- Clear separation of concerns
- Easy to add new tools

### 5. **Monitoring**
- Comprehensive health checks
- Cache statistics and monitoring
- Detailed logging and error tracking

## Migration Strategy

### Phase 1: Parallel Deployment
- Deploy MCP Gateway alongside existing system
- Keep existing custom implementation as fallback
- Test MCP functionality with subset of tools

### Phase 2: Gradual Migration
- Migrate tools one by one to MCP
- Monitor performance and reliability
- Update client code to use MCP adapter

### Phase 3: Full Migration
- Remove custom implementation
- Use MCP as primary interface
- Optimize cache policies and performance

## Testing

### Unit Tests
```bash
cd src/mcp_gateway
python -m pytest tests/
```

### Integration Tests
```bash
# Start services
docker-compose -f docker-compose.mcp.yml up -d

# Run integration tests
python tests/integration_test.py
```

### Load Testing
```bash
# Test with multiple concurrent requests
python tests/load_test.py --concurrent 100 --duration 60
```

## Monitoring

### Health Endpoints
- `/health` - Overall system health
- `/cache/stats` - Cache statistics
- `/tools` - Available tools

### Metrics
- Request latency
- Cache hit/miss ratio
- Error rates
- Tool availability

### Logging
- Structured logging with correlation IDs
- Request/response logging
- Error tracking and alerting

## Future Enhancements

### Phase B - Advanced Features
- [ ] Tool versioning and compatibility
- [ ] Advanced caching strategies (Redis, Memcached)
- [ ] Rate limiting and throttling
- [ ] Authentication and authorization
- [ ] Tool composition and workflows

### Phase C - Enterprise Features
- [ ] Multi-tenant support
- [ ] Advanced monitoring and alerting
- [ ] Tool marketplace
- [ ] Custom tool development framework
- [ ] Integration with external MCP servers

## Troubleshooting

### Common Issues

1. **MCP Gateway not responding**
   - Check if service is running: `docker ps | grep mcp-gateway`
   - Check logs: `docker logs mcp-gateway`
   - Verify health: `curl http://localhost:8020/health`

2. **Tool calls failing**
   - Check tool server health
   - Verify endpoint configuration
   - Check network connectivity

3. **Cache issues**
   - Clear cache: `curl -X DELETE http://localhost:8020/cache`
   - Check cache stats: `curl http://localhost:8020/cache/stats`
   - Verify TTL settings

4. **Fallback not working**
   - Check fallback configuration
   - Verify custom implementation endpoints
   - Check error logs for fallback attempts

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Update documentation
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.
