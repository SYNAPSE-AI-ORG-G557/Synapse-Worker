#!/usr/bin/env python3
"""
Connect to the running Synapse MCP Gateway Docker container
"""
import subprocess
import json
import time

def connect_to_docker_mcp():
    """Connect to the running MCP Gateway Docker container"""
    print("Connecting to Synapse MCP Gateway Docker container...")
    
    # First, let's check if the container is running
    try:
        result = subprocess.run(
            ["docker", "ps", "--filter", "name=synapse-mcp-gateway", "--format", "{{.Names}}"],
            capture_output=True,
            text=True
        )
        
        if "synapse-mcp-gateway" in result.stdout:
            print("✅ MCP Gateway container is running!")
        else:
            print("❌ MCP Gateway container is not running")
            print("Starting the container...")
            subprocess.run(["docker", "start", "synapse-mcp-gateway"])
            time.sleep(5)
            
    except Exception as e:
        print(f"Error checking container status: {e}")
        return False
    
    # Create the MCP Inspector command to connect to the Docker container
    inspector_cmd = [
        "npx", 
        "@modelcontextprotocol/inspector",
        "--transport", "stdio",
        "--command", "docker",
        "--args", "exec", "-i", "synapse-mcp-gateway", "python", "src/mcp_gateway/test_mcp_gateway.py"
    ]
    
    print("Starting MCP Inspector with Docker connection...")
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

if __name__ == "__main__":
    connect_to_docker_mcp()
