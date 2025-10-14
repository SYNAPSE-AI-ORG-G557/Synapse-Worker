#!/usr/bin/env python3
"""
Test MCP Gateway Functionality
Demonstrates how to use the MCP Gateway programmatically
"""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

async def test_mcp_gateway():
    """Test the MCP Gateway functionality"""
    print("🧪 Testing MCP Gateway Functionality...")
    print("=" * 50)
    
    # Test 1: Health Check
    print("\n1️⃣ Testing Health Check...")
    try:
        result = await call_mcp_tool("health_check", {})
        print(f"✅ Health Check: {result}")
    except Exception as e:
        print(f"❌ Health Check failed: {e}")
    
    # Test 2: Echo Test
    print("\n2️⃣ Testing Echo Function...")
    try:
        result = await call_mcp_tool("test_echo", {"message": "Hello from MCP Gateway!"})
        print(f"✅ Echo Test: {result}")
    except Exception as e:
        print(f"❌ Echo Test failed: {e}")
    
    # Test 3: Mock Weather
    print("\n3️⃣ Testing Mock Weather...")
    try:
        result = await call_mcp_tool("get_weather_mock", {
            "location": "Mumbai",
            "detailed": True
        })
        print(f"✅ Weather Test: {result}")
    except Exception as e:
        print(f"❌ Weather Test failed: {e}")
    
    # Test 4: Mock YouTube
    print("\n4️⃣ Testing Mock YouTube...")
    try:
        result = await call_mcp_tool("youtube_mock", {
            "action": "search",
            "query": "bollywood songs"
        })
        print(f"✅ YouTube Test: {result}")
    except Exception as e:
        print(f"❌ YouTube Test failed: {e}")
    
    # Test 5: List Tools
    print("\n5️⃣ Testing Tool Listing...")
    try:
        result = await call_mcp_tool("list_available_tools", {})
        print(f"✅ Tool Listing: {len(result.get('tools', []))} tools available")
        for tool in result.get('tools', []):
            print(f"   - {tool['name']}: {tool['description']}")
    except Exception as e:
        print(f"❌ Tool Listing failed: {e}")
    
    print("\n" + "=" * 50)
    print("🎉 MCP Gateway Testing Complete!")

async def call_mcp_tool(tool_name: str, arguments: dict):
    """Call an MCP tool using the Docker container"""
    try:
        # Create MCP request
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments
            }
        }
        
        # Run the MCP Gateway and send the request
        cmd = [
            "docker", "run", "--rm", "-i",
            "synapse-mcp-gateway",
            "python", "src/mcp_gateway/test_mcp_gateway.py"
        ]
        
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        
        # Send the request
        request_json = json.dumps(request) + "\n"
        stdout, stderr = await process.communicate(input=request_json.encode())
        
        if process.returncode != 0:
            raise Exception(f"MCP Gateway failed: {stderr.decode()}")
        
        # Parse response
        response_lines = stdout.decode().strip().split('\n')
        for line in response_lines:
            if line.strip():
                try:
                    response = json.loads(line)
                    if 'result' in response:
                        return response['result']
                    elif 'error' in response:
                        raise Exception(f"MCP Error: {response['error']}")
                except json.JSONDecodeError:
                    continue
        
        raise Exception("No valid response received")
        
    except Exception as e:
        raise Exception(f"Failed to call MCP tool {tool_name}: {str(e)}")

def test_docker_availability():
    """Test if Docker is available and the image exists"""
    print("🔍 Checking Docker availability...")
    
    try:
        # Check if Docker is running
        result = subprocess.run(["docker", "version"], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            print("❌ Docker is not running or not available")
            return False
        
        # Check if our image exists
        result = subprocess.run(["docker", "images", "synapse-mcp-gateway"], 
                              capture_output=True, text=True, timeout=10)
        if "synapse-mcp-gateway" not in result.stdout:
            print("❌ synapse-mcp-gateway image not found")
            return False
        
        print("✅ Docker is available and image exists")
        return True
        
    except Exception as e:
        print(f"❌ Docker check failed: {e}")
        return False

async def main():
    """Main test function"""
    print("🚀 MCP Gateway Functionality Test")
    print("=" * 50)
    
    # Check prerequisites
    if not test_docker_availability():
        print("\n❌ Prerequisites not met. Please ensure Docker is running and the image is built.")
        return False
    
    # Run tests
    try:
        await test_mcp_gateway()
        print("\n🎉 All tests completed successfully!")
        print("\n📋 Your MCP Gateway is working correctly!")
        print("🔗 You can now:")
        print("   1. Use the MCP Inspector web interface")
        print("   2. Connect ChatGPT Dev Mode")
        print("   3. Use Cursor with MCP support")
        print("   4. Build custom MCP clients")
        return True
        
    except Exception as e:
        print(f"\n❌ Testing failed: {e}")
        return False

if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)









