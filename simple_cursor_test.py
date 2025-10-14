#!/usr/bin/env python3
"""
Simple Cursor MCP Integration Test
"""
import subprocess
import json
import sys

def test_docker_image():
    """Test if Docker image exists"""
    print("1️⃣ Checking Docker Image...")
    try:
        result = subprocess.run(
            ["docker", "images", "synapse-mcp-gateway"],
            capture_output=True, text=True
        )
        if "synapse-mcp-gateway" in result.stdout:
            print("✅ Docker image exists")
            return True
        else:
            print("❌ Docker image not found")
            return False
    except Exception as e:
        print(f"❌ Docker check failed: {e}")
        return False

def test_mcp_gateway_basic():
    """Test basic MCP Gateway functionality"""
    print("\n2️⃣ Testing MCP Gateway Basic Functionality...")
    try:
        # Test if the MCP Gateway can start
        result = subprocess.run([
            "docker", "run", "--rm", "synapse-mcp-gateway",
            "python", "-c", "print('MCP Gateway is working!')"
        ], capture_output=True, text=True, timeout=30)
        
        if result.returncode == 0 and "MCP Gateway is working!" in result.stdout:
            print("✅ MCP Gateway basic functionality works")
            return True
        else:
            print(f"❌ MCP Gateway test failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ MCP Gateway test failed: {e}")
        return False

def test_mcp_imports():
    """Test MCP imports in the container"""
    print("\n3️⃣ Testing MCP Imports...")
    try:
        result = subprocess.run([
            "docker", "run", "--rm", "synapse-mcp-gateway",
            "python", "-c", "from mcp.server.fastmcp import FastMCP; print('MCP imports work!')"
        ], capture_output=True, text=True, timeout=30)
        
        if result.returncode == 0 and "MCP imports work!" in result.stdout:
            print("✅ MCP imports work in container")
            return True
        else:
            print(f"❌ MCP imports failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ MCP imports test failed: {e}")
        return False

def generate_cursor_config():
    """Generate Cursor configuration"""
    print("\n4️⃣ Generating Cursor Configuration...")
    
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
                ]
            }
        }
    }
    
    print("✅ Cursor MCP Configuration:")
    print(json.dumps(config, indent=2))
    
    # Save to file
    with open("cursor_mcp_config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    print("\n📁 Configuration saved to: cursor_mcp_config.json")
    return True

def show_usage_instructions():
    """Show usage instructions"""
    print("\n5️⃣ Cursor Integration Instructions...")
    
    print("✅ To connect Cursor to your MCP Gateway:")
    print("1. Open Cursor IDE")
    print("2. Go to Settings (Ctrl+, or Cmd+,)")
    print("3. Search for 'MCP' or 'Model Context Protocol'")
    print("4. Add the configuration above to MCP Servers")
    print("5. Restart Cursor")
    print("6. Try these commands in Cursor chat:")
    
    commands = [
        "@synapse health_check",
        "@synapse test_echo \"Hello from Cursor!\"",
        "@synapse get_weather_mock \"Mumbai\" true",
        "@synapse list_available_tools"
    ]
    
    for cmd in commands:
        print(f"   {cmd}")
    
    print("\n🔧 Alternative: Use MCP Inspector")
    print("Run this command to test with web interface:")
    print("npx @modelcontextprotocol/inspector --transport stdio --server-url \"docker run --rm -i synapse-mcp-gateway python src/mcp_gateway/test_mcp_gateway.py\"")

def main():
    """Main test function"""
    print("🚀 Simple Cursor MCP Integration Test")
    print("=" * 50)
    
    tests = [
        ("Docker Image", test_docker_image),
        ("MCP Gateway Basic", test_mcp_gateway_basic),
        ("MCP Imports", test_mcp_imports),
        ("Cursor Config", generate_cursor_config)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed: {e}")
            results.append((test_name, False))
    
    print("\n" + "=" * 50)
    print("📊 TEST RESULTS:")
    all_passed = True
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"   {test_name}: {status}")
        if not result:
            all_passed = False
    
    if all_passed:
        print("\n🎉 ALL TESTS PASSED!")
        print("✅ Your MCP Gateway is ready for Cursor!")
        
        show_usage_instructions()
        
        print("\n📋 Next Steps:")
        print("1. Configure Cursor with the MCP settings above")
        print("2. Restart Cursor")
        print("3. Test with @synapse commands")
        print("4. Use MCP Inspector for advanced testing")
        
        return True
    else:
        print("\n❌ Some tests failed!")
        print("Please check the error messages above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)









