# 🎯 CURSOR MCP INTEGRATION GUIDE

## **🚀 Connect Your Synapse MCP Gateway to Cursor**

---

## **📋 PREREQUISITES**

### **✅ What You Need:**
1. **Cursor IDE** - Latest version with MCP support
2. **Docker** - Running and accessible
3. **Synapse MCP Gateway** - Built and tested (✅ Done!)

---

## **🔧 STEP 1: CURSOR MCP CONFIGURATION**

### **1.1 Open Cursor Settings**
1. Open Cursor IDE
2. Go to **Settings** (Ctrl+, or Cmd+,)
3. Search for **"MCP"** in settings
4. Look for **"MCP Servers"** or **"Model Context Protocol"**

### **1.2 Add MCP Server Configuration**
Add this configuration to your Cursor MCP settings:

```json
{
  "mcpServers": {
    "synapse": {
      "command": "docker",
      "args": [
        "run", 
        "--rm", 
        "-i", 
        "synapse-mcp-gateway", 
        "python", 
        "src/mcp_gateway/test_mcp_gateway.py"
      ],
      "env": {}
    }
  }
}
```

### **1.3 Alternative Configuration (if above doesn't work)**
If Cursor uses a different format, try:

```json
{
  "synapse": {
    "command": "docker",
    "args": [
      "run", 
      "--rm", 
      "-i", 
      "synapse-mcp-gateway", 
      "python", 
      "src/mcp_gateway/test_mcp_gateway.py"
    ]
  }
}
```

---

## **🧪 STEP 2: TEST MCP CONNECTION**

### **2.1 Restart Cursor**
After adding the MCP configuration:
1. **Restart Cursor** completely
2. Wait for it to initialize
3. Check the status bar for MCP connection indicators

### **2.2 Test MCP Tools in Cursor**
Try these commands in Cursor's chat:

```
@synapse health_check
```

```
@synapse test_echo "Hello from Cursor!"
```

```
@synapse get_weather_mock "Mumbai" true
```

```
@synapse list_available_tools
```

---

## **🌐 STEP 3: EXTERNAL TOOL TESTING**

### **3.1 Test with MCP Inspector**
```bash
# Run MCP Inspector
npx @modelcontextprotocol/inspector --transport stdio --server-url "docker run --rm -i synapse-mcp-gateway python src/mcp_gateway/test_mcp_gateway.py"
```

### **3.2 Test with Custom MCP Client**
Create a test client:

```python
# test_cursor_integration.py
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def test_synapse_mcp():
    """Test Synapse MCP Gateway"""
    params = StdioServerParameters(
        command="docker",
        args=["run", "--rm", "-i", "synapse-mcp-gateway", "python", "src/mcp_gateway/test_mcp_gateway.py"]
    )
    
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            
            # List tools
            tools = await session.list_tools()
            print(f"Available tools: {len(tools.tools)}")
            
            # Test health check
            result = await session.call_tool("health_check", {})
            print(f"Health check: {result.content}")
            
            # Test echo
            result = await session.call_tool("test_echo", {"message": "Hello from external client!"})
            print(f"Echo test: {result.content}")

if __name__ == "__main__":
    asyncio.run(test_synapse_mcp())
```

---

## **🔍 STEP 4: TROUBLESHOOTING**

### **4.1 Common Issues**

#### **Issue: Cursor doesn't recognize MCP**
**Solution:**
1. Ensure Cursor version supports MCP
2. Check MCP settings format
3. Restart Cursor completely

#### **Issue: Docker command not found**
**Solution:**
1. Ensure Docker is running
2. Test Docker command manually:
   ```bash
   docker run --rm synapse-mcp-gateway python src/mcp_gateway/test_mcp_gateway.py
   ```

#### **Issue: MCP Gateway not responding**
**Solution:**
1. Check if image exists:
   ```bash
   docker images | grep synapse-mcp-gateway
   ```
2. Rebuild if needed:
   ```bash
   docker build -f Dockerfile.mcp-gateway -t synapse-mcp-gateway .
   ```

### **4.2 Debug Commands**

```bash
# Check Docker status
docker ps

# Check MCP Gateway logs
docker logs synapse-mcp-gateway

# Test MCP Gateway directly
docker run --rm synapse-mcp-gateway python src/mcp_gateway/test_mcp_gateway.py

# List available tools
docker run --rm synapse-mcp-gateway python -c "
import sys
sys.path.append('/app')
from src.mcp_gateway.test_mcp_gateway import mcp
print('Available tools:', [tool.name for tool in mcp.list_tools()])
"
```

---

## **🎯 STEP 5: ADVANCED TESTING**

### **5.1 Test Real Microservices Integration**
Once basic MCP is working, test with real services:

```bash
# Start your full Synapse system
cd C:\Users\gvkss\Synapse-Infra
docker-compose -f docker-compose.dev.yml up -d

# Test with real MCP Gateway (not mock)
docker run --rm --network synapse-infra_default synapse-mcp-gateway python src/mcp_gateway/official_mcp_gateway.py
```

### **5.2 Test Production Tools**
Update Cursor configuration to use real tools:

```json
{
  "mcpServers": {
    "synapse": {
      "command": "docker",
      "args": [
        "run", 
        "--rm", 
        "-i", 
        "--network", "synapse-infra_default",
        "synapse-mcp-gateway", 
        "python", 
        "src/mcp_gateway/official_mcp_gateway.py"
      ]
    }
  }
}
```

---

## **🚀 STEP 6: PRODUCTION USAGE**

### **6.1 Available Production Tools**
Once connected to real services, you'll have:

- **🎵 YouTube**: `youtube_search_and_play`, `youtube_voice_control`, `youtube_play_trending`
- **🌤️ Weather**: `get_weather` (all Indian cities)
- **⏰ Scheduling**: `set_daily_schedule`, `set_alarm`, `set_reminder`
- **📁 Files**: `read_file`, `write_file`, `update_file`, `search_file`
- **🌐 Web**: `web_search`, `open_url`
- **📧 Communication**: `send_email`, `create_event`
- **🔧 System**: `shell_command`, `run_automation`

### **6.2 Example Usage in Cursor**
```
@synapse get_weather "Mumbai" true
@synapse youtube_search_and_play "bollywood songs"
@synapse set_alarm "07:00" "Wake up for work!"
@synapse read_file "notes.txt"
@synapse web_search "latest AI developments"
```

---

## **📊 VERIFICATION CHECKLIST**

### **✅ Basic Connection:**
- [ ] Cursor recognizes MCP server
- [ ] `@synapse` commands work
- [ ] Health check responds
- [ ] Tool listing works

### **✅ External Testing:**
- [ ] MCP Inspector connects
- [ ] Custom client works
- [ ] Docker commands execute
- [ ] Error handling works

### **✅ Production Ready:**
- [ ] Real microservices connected
- [ ] All tools available
- [ ] Authentication working
- [ ] Performance acceptable

---

## **🎉 SUCCESS INDICATORS**

### **You'll know it's working when:**
1. **Cursor shows MCP connection** in status bar
2. **`@synapse` commands respond** with tool results
3. **MCP Inspector shows tools** in web interface
4. **Custom clients can connect** and call tools
5. **Real services respond** through MCP Gateway

---

## **🔗 USEFUL COMMANDS**

### **Quick Test Commands:**
```bash
# Test MCP Gateway
docker run --rm synapse-mcp-gateway python src/mcp_gateway/test_mcp_gateway.py

# Test with Inspector
npx @modelcontextprotocol/inspector --transport stdio --server-url "docker run --rm -i synapse-mcp-gateway python src/mcp_gateway/test_mcp_gateway.py"

# Check Docker status
docker ps | grep synapse

# View logs
docker logs synapse-mcp-gateway
```

### **Cursor Commands:**
```
@synapse health_check
@synapse test_echo "Hello Cursor!"
@synapse list_available_tools
@synapse get_weather_mock "Delhi" true
@synapse youtube_mock "search" "trending music"
```

---

## **🎯 NEXT STEPS**

1. **Configure Cursor** with MCP settings
2. **Test basic connection** with mock tools
3. **Verify external tools** work
4. **Connect to real services** for production use
5. **Build custom workflows** using MCP tools

**Your Synapse MCP Gateway is ready for Cursor integration!** 🚀









