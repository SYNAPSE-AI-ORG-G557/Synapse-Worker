#!/usr/bin/env python3
"""
Connect to Synapse MCP Gateway using MCP Inspector
"""
import asyncio
import subprocess
import sys
import os
from pathlib import Path

async def connect_mcp_inspector():
    """Connect to the Synapse MCP Gateway using MCP Inspector"""
    print("🔍 Connecting to Synapse MCP Gateway with Inspector...")
    
    # Get the path to the MCP Gateway script
    gateway_script = Path(__file__).parent / "src" / "mcp_gateway" / "test_mcp_gateway.py"
    
    if not gateway_script.exists():
        print(f"❌ MCP Gateway script not found at: {gateway_script}")
        return False
    
    print(f"✅ Found MCP Gateway script: {gateway_script}")
    
    # Create the MCP Inspector command
    inspector_cmd = [
        "npx", 
        "@modelcontextprotocol/inspector",
        "--transport", "stdio",
        "--command", "python",
        "--args", str(gateway_script)
    ]
    
    print("🚀 Starting MCP Inspector...")
    print(f"Command: {' '.join(inspector_cmd)}")
    
    try:
        # Start the MCP Inspector
        process = subprocess.Popen(
            inspector_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        print("✅ MCP Inspector started!")
        print("🌐 The Inspector should open in your browser at: http://localhost:6274")
        print("📋 Available tools in your Synapse Gateway:")
        print("   - health_check() - Check gateway health")
        print("   - test_echo(message) - Echo back messages")
        print("   - get_weather_mock(location, detailed) - Mock weather data")
        print("   - youtube_mock(action, query) - Mock YouTube operations")
        print("   - list_available_tools() - List all available tools")
        print("\n🎯 Try calling these tools in the Inspector!")
        print("\nPress Ctrl+C to stop the Inspector...")
        
        # Wait for the process
        process.wait()
        
    except KeyboardInterrupt:
        print("\n🛑 Stopping MCP Inspector...")
        process.terminate()
        process.wait()
        print("✅ MCP Inspector stopped.")
    except Exception as e:
        print(f"❌ Error starting MCP Inspector: {e}")
        return False
    
    return True

async def test_direct_connection():
    """Test direct connection to MCP Gateway"""
    print("\n🧪 Testing direct MCP Gateway connection...")
    
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from contextlib import AsyncExitStack
        
        gateway_script = Path(__file__).parent / "src" / "mcp_gateway" / "test_mcp_gateway.py"
        
        async with AsyncExitStack() as stack:
            # Set up stdio connection to the MCP Gateway
            params = StdioServerParameters(
                command="python", 
                args=[str(gateway_script)]
            )
            stdio = await stack.enter_async_context(stdio_client(params))
            reader, writer = stdio
            session = await stack.enter_async_context(ClientSession(reader, writer))
            
            # Initialize the session
            await session.initialize()
            print("✅ MCP session initialized")
            
            # List available tools
            tools = await session.list_tools()
            print(f"✅ Found {len(tools.tools)} available tools:")
            for tool in tools.tools:
                print(f"   - {tool.name}: {tool.description}")
            
            # Test a simple tool call
            result = await session.call_tool("health_check", {})
            print(f"✅ Health check result: {result.content}")
            
            return True
            
    except ImportError as e:
        print(f"❌ MCP client import failed: {e}")
        print("💡 Install MCP client: pip install mcp[cli]")
        return False
    except Exception as e:
        print(f"❌ Direct connection test failed: {e}")
        return False

async def main():
    """Main function"""
    print("🚀 Synapse MCP Gateway Inspector Connection")
    print("=" * 50)
    
    # Test direct connection first
    direct_success = await test_direct_connection()
    
    if direct_success:
        print("\n🎉 Direct connection successful! Starting Inspector...")
        await connect_mcp_inspector()
    else:
        print("\n⚠️  Direct connection failed, but trying Inspector anyway...")
        await connect_mcp_inspector()

if __name__ == "__main__":
    asyncio.run(main())
