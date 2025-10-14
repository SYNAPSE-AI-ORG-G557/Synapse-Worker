#!/usr/bin/env python3
"""
Test Cursor MCP Integration
Verifies that the MCP Gateway works with external clients
"""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

async def test_mcp_gateway_for_cursor():
    """Test MCP Gateway compatibility with Cursor"""
    print("🧪 Testing MCP Gateway for Cursor Integration...")
    print("=" * 60)
    
    # Test 1: Verify Docker image exists
    print("\n1️⃣ Checking Docker Image...")
    try:
        result = subprocess.run(
            ["docker", "images", "synapse-mcp-gateway"],
            capture_output=True, text=True, timeout=10
        )
        if "synapse-mcp-gateway" in result.stdout:
            print("✅ Docker image exists")
        else:
            print("❌ Docker image not found")
            return False
    except Exception as e:
        print(f"❌ Docker check failed: {e}")
        return False
    
    # Test 2: Test MCP Gateway startup
    print("\n2️⃣ Testing MCP Gateway Startup...")
    try:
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
        
        # Send a simple MCP request
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {}
        }
        
        stdout, stderr = await process.communicate(
            input=(json.dumps(request) + "\n").encode(),
            timeout=10
        )
        
        if process.returncode == 0:
            print("✅ MCP Gateway starts successfully")
            print(f"   Response: {stdout.decode()[:100]}...")
        else:
            print(f"❌ MCP Gateway failed to start: {stderr.decode()}")
            return False
            
    except Exception as e:
        print(f"❌ MCP Gateway startup test failed: {e}")
        return False
    
    # Test 3: Test tool discovery
    print("\n3️⃣ Testing Tool Discovery...")
    try:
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
        
        # Send tools/list request
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {}
        }
        
        stdout, stderr = await process.communicate(
            input=(json.dumps(request) + "\n").encode(),
            timeout=10
        )
        
        response = json.loads(stdout.decode().strip())
        if "result" in response and "tools" in response["result"]:
            tools = response["result"]["tools"]
            print(f"✅ Tool discovery working - {len(tools)} tools found")
            for tool in tools:
                print(f"   - {tool['name']}: {tool['description']}")
        else:
            print(f"❌ Tool discovery failed: {response}")
            return False
            
    except Exception as e:
        print(f"❌ Tool discovery test failed: {e}")
        return False
    
    # Test 4: Test tool execution
    print("\n4️⃣ Testing Tool Execution...")
    try:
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
        
        # Send tools/call request
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "health_check",
                "arguments": {}
            }
        }
        
        stdout, stderr = await process.communicate(
            input=(json.dumps(request) + "\n").encode(),
            timeout=10
        )
        
        response = json.loads(stdout.decode().strip())
        if "result" in response:
            print("✅ Tool execution working")
            print(f"   Health check result: {response['result']}")
        else:
            print(f"❌ Tool execution failed: {response}")
            return False
            
    except Exception as e:
        print(f"❌ Tool execution test failed: {e}")
        return False
    
    return True

def generate_cursor_config():
    """Generate Cursor MCP configuration"""
    print("\n5️⃣ Generating Cursor Configuration...")
    
    config = {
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
    
    config_file = Path("cursor_mcp_config.json")
    with open(config_file, "w") as f:
        json.dump(config, f, indent=2)
    
    print(f"✅ Cursor configuration saved to: {config_file}")
    print("\n📋 Add this to your Cursor MCP settings:")
    print(json.dumps(config, indent=2))
    
    return config_file

def show_usage_examples():
    """Show usage examples for Cursor"""
    print("\n6️⃣ Cursor Usage Examples...")
    
    examples = [
        "@synapse health_check",
        "@synapse test_echo \"Hello from Cursor!\"",
        "@synapse get_weather_mock \"Mumbai\" true",
        "@synapse youtube_mock \"search\" \"bollywood songs\"",
        "@synapse list_available_tools"
    ]
    
    print("✅ Try these commands in Cursor:")
    for example in examples:
        print(f"   {example}")
    
    print("\n📋 After connecting to real services, you can use:")
    real_examples = [
        "@synapse get_weather \"Delhi\" true",
        "@synapse youtube_search_and_play \"trending music\"",
        "@synapse set_alarm \"07:00\" \"Wake up!\"",
        "@synapse read_file \"notes.txt\"",
        "@synapse web_search \"latest AI news\""
    ]
    
    for example in real_examples:
        print(f"   {example}")

async def main():
    """Main test function"""
    print("🚀 Cursor MCP Integration Test")
    print("=" * 60)
    
    # Run tests
    success = await test_mcp_gateway_for_cursor()
    
    if success:
        print("\n" + "=" * 60)
        print("🎉 ALL TESTS PASSED!")
        print("✅ Your MCP Gateway is ready for Cursor integration!")
        
        # Generate configuration
        config_file = generate_cursor_config()
        
        # Show usage examples
        show_usage_examples()
        
        print("\n📋 Next Steps:")
        print("1. Copy the configuration above to Cursor MCP settings")
        print("2. Restart Cursor")
        print("3. Try the example commands")
        print("4. Test with MCP Inspector if needed")
        
        return True
    else:
        print("\n" + "=" * 60)
        print("❌ Some tests failed!")
        print("Please check the error messages above and fix the issues.")
        return False

if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)









