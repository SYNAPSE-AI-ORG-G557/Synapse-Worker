#!/usr/bin/env python3
"""
Simple MCP Inspector Connection for Synapse Gateway
"""
import subprocess
import sys
import os
from pathlib import Path

def connect_mcp_inspector():
    """Connect to the Synapse MCP Gateway using MCP Inspector"""
    print("Connecting to Synapse MCP Gateway with Inspector...")
    
    # Get the path to the MCP Gateway script
    gateway_script = Path(__file__).parent / "src" / "mcp_gateway" / "test_mcp_gateway.py"
    
    if not gateway_script.exists():
        print(f"MCP Gateway script not found at: {gateway_script}")
        return False
    
    print(f"Found MCP Gateway script: {gateway_script}")
    
    # Create the MCP Inspector command with proper formatting
    inspector_cmd = [
        "npx", 
        "@modelcontextprotocol/inspector",
        "--transport", "stdio",
        "--command", "python",
        "--args", str(gateway_script)
    ]
    
    print("Starting MCP Inspector...")
    print(f"Command: {' '.join(inspector_cmd)}")
    
    try:
        # Start the MCP Inspector
        process = subprocess.Popen(
            inspector_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        print("MCP Inspector started!")
        print("The Inspector should open in your browser at: http://localhost:6274")
        print("Available tools in your Synapse Gateway:")
        print("   - health_check() - Check gateway health")
        print("   - test_echo(message) - Echo back messages")
        print("   - get_weather_mock(location, detailed) - Mock weather data")
        print("   - youtube_mock(action, query) - Mock YouTube operations")
        print("   - list_available_tools() - List all available tools")
        print("\nTry calling these tools in the Inspector!")
        print("\nPress Ctrl+C to stop the Inspector...")
        
        # Wait for the process
        process.wait()
        
    except KeyboardInterrupt:
        print("\nStopping MCP Inspector...")
        process.terminate()
        process.wait()
        print("MCP Inspector stopped.")
    except Exception as e:
        print(f"Error starting MCP Inspector: {e}")
        return False
    
    return True

if __name__ == "__main__":
    connect_mcp_inspector()
