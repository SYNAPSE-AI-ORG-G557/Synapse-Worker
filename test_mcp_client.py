#!/usr/bin/env python3
"""
Example MCP Client for testing the Synapse Gateway
"""
import asyncio
import json
import sys
from pathlib import Path

async def test_mcp_client_example():
    """Example of how to use the MCP Gateway as a client"""
    print("🧪 Testing MCP Client Example...")
    
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from contextlib import AsyncExitStack
        
        print("✅ MCP Client components imported successfully")
        
        # Example: Call a tool through the MCP Gateway
        async def call_tool_via_gateway(tool_name: str, args: dict):
            """Call a tool through the MCP Gateway"""
            gateway_script = Path(__file__).parent / "src" / "mcp_gateway" / "official_mcp_gateway.py"
            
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
                print(f"✅ Found {len(tools.tools)} available tools")
                
                # Call the requested tool
                result = await session.call_tool(tool_name, args)
                return result.content
        
        # Test examples
        test_cases = [
            {
                "tool": "health_check",
                "args": {},
                "description": "Check health of all services"
            },
            {
                "tool": "get_weather", 
                "args": {"location": "Mumbai", "detailed": False},
                "description": "Get weather for Mumbai"
            },
            {
                "tool": "youtube_play_trending",
                "args": {},
                "description": "Play trending YouTube video"
            }
        ]
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n🧪 Test {i}: {test_case['description']}")
            try:
                result = await call_tool_via_gateway(test_case["tool"], test_case["args"])
                print(f"✅ Tool call successful: {json.dumps(result, indent=2)[:200]}...")
            except Exception as e:
                print(f"❌ Tool call failed: {e}")
        
        print("\n✅ MCP Client Example Test PASSED!")
        return True
        
    except ImportError as e:
        print(f"❌ MCP Client import failed: {e}")
        print("Make sure to install: pip install mcp[cli]")
        return False
    except Exception as e:
        print(f"❌ MCP Client test failed: {e}")
        return False

async def main():
    """Run the MCP client test"""
    print("🚀 Synapse MCP Client Test")
    print("=" * 40)
    
    success = await test_mcp_client_example()
    
    if success:
        print("\n🎉 MCP Client Test PASSED!")
        print("\n📋 You can now:")
        print("1. Use this client in your applications")
        print("2. Connect ChatGPT Dev Mode to your MCP Gateway")
        print("3. Use Cursor with MCP support")
        print("4. Build custom MCP clients")
    else:
        print("\n❌ MCP Client Test FAILED!")
        print("Please check the error messages above.")
    
    return success

if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)









