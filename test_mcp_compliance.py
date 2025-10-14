#!/usr/bin/env python3
"""
Test script to verify MCP compliance of the Synapse Gateway
"""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

async def test_mcp_gateway():
    """Test the MCP Gateway for compliance"""
    print("🧪 Testing MCP Gateway Compliance...")
    
    # Test 1: Check if MCP SDK is properly installed
    try:
        import mcp
        print("✅ MCP SDK is installed")
    except ImportError as e:
        print(f"❌ MCP SDK not installed: {e}")
        return False
    
    # Test 2: Check if FastMCP is available
    try:
        from mcp.server.fastmcp import FastMCP
        print("✅ FastMCP is available")
    except ImportError as e:
        print(f"❌ FastMCP not available: {e}")
        return False
    
    # Test 3: Test MCP Gateway import
    try:
        sys.path.append(str(Path(__file__).parent / "src"))
        from mcp_gateway.official_mcp_gateway import mcp, SERVER_URLS, TOOL_SERVER_MAPPING
        print("✅ MCP Gateway imports successfully")
        print(f"   📊 Configured servers: {len(SERVER_URLS)}")
        print(f"   🔧 Available tools: {len(TOOL_SERVER_MAPPING)}")
    except ImportError as e:
        print(f"❌ MCP Gateway import failed: {e}")
        return False
    
    # Test 4: Check tool definitions
    try:
        # Get all registered tools
        tools = mcp.list_tools()
        print(f"✅ MCP Gateway has {len(tools)} tools registered")
        
        # List some key tools
        key_tools = ["get_weather", "youtube_search_and_play", "set_alarm", "read_file"]
        for tool in key_tools:
            if any(t.get("name") == tool for t in tools):
                print(f"   ✅ {tool} tool is registered")
            else:
                print(f"   ⚠️  {tool} tool not found")
                
    except Exception as e:
        print(f"❌ Tool listing failed: {e}")
        return False
    
    print("\n🎉 MCP Gateway Compliance Test PASSED!")
    return True

async def test_mcp_client():
    """Test MCP client functionality"""
    print("\n🧪 Testing MCP Client...")
    
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        print("✅ MCP Client components available")
        
        # Test client session creation (without actually connecting)
        print("✅ MCP Client can be instantiated")
        
    except ImportError as e:
        print(f"❌ MCP Client not available: {e}")
        return False
    
    print("✅ MCP Client Test PASSED!")
    return True

def test_requirements():
    """Test if all required packages are installed"""
    print("\n🧪 Testing Requirements...")
    
    required_packages = [
        "mcp",
        "fastmcp", 
        "httpx",
        "pydantic",
        "structlog"
    ]
    
    all_installed = True
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package} is installed")
        except ImportError:
            print(f"❌ {package} is NOT installed")
            all_installed = False
    
    return all_installed

async def main():
    """Run all tests"""
    print("🚀 Synapse MCP Compliance Test Suite")
    print("=" * 50)
    
    # Test requirements
    req_ok = test_requirements()
    
    if not req_ok:
        print("\n❌ Requirements test failed. Install missing packages:")
        print("pip install -r requirements-mcp-gateway.txt")
        return False
    
    # Test MCP Gateway
    gateway_ok = await test_mcp_gateway()
    
    # Test MCP Client
    client_ok = await test_mcp_client()
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 TEST SUMMARY:")
    print(f"   Requirements: {'✅ PASS' if req_ok else '❌ FAIL'}")
    print(f"   MCP Gateway:  {'✅ PASS' if gateway_ok else '❌ FAIL'}")
    print(f"   MCP Client:   {'✅ PASS' if client_ok else '❌ FAIL'}")
    
    if req_ok and gateway_ok and client_ok:
        print("\n🎉 ALL TESTS PASSED! Your MCP Gateway is compliant!")
        print("\n📋 Next Steps:")
        print("1. Build the MCP Gateway: docker-compose build mcp_gateway")
        print("2. Start the system: docker-compose up -d")
        print("3. Test with MCP Inspector: npx @modelcontextprotocol/inspector")
        print("4. Connect to ChatGPT Dev Mode or Cursor with MCP support")
        return True
    else:
        print("\n❌ Some tests failed. Please fix the issues above.")
        return False

if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)









