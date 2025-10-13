"""
MCP Tool Registry - Defines all available tools with their schemas
"""
from typing import Dict, List, Any
from schemas import MCPTool, ToolSchema, ParameterSchema, ParameterType

class MCPToolRegistry:
    """Registry of all MCP tools with their schemas and endpoints"""
    
    def __init__(self):
        self.tools: Dict[str, MCPTool] = {}
        self._register_tools()
    
    def _register_tools(self):
        """Register all available MCP tools"""
        
        # Weather Tool
        self.tools["get_weather"] = MCPTool(
            name="get_weather",
            description="Get current weather information for a location",
            inputSchema={
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name or location to get weather for"
                    },
                    "detailed": {
                        "type": "boolean",
                        "description": "Get detailed weather information"
                    }
                },
                "required": ["location"]
            },
            examples=[
                {
                    "name": "Get weather for London",
                    "arguments": {"location": "London"}
                },
                {
                    "name": "Get weather for Mumbai",
                    "arguments": {"location": "Mumbai"}
                },
                {
                    "name": "Get detailed weather for Delhi",
                    "arguments": {"location": "Delhi", "detailed": True}
                }
            ]
        )
        
        # YouTube Tools
        self.tools["youtube_search_and_play"] = MCPTool(
            name="youtube_search_and_play",
            description="Search YouTube and play the top result",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query for YouTube"
                    }
                },
                "required": ["query"]
            },
            examples=[
                {
                    "name": "Play a song",
                    "arguments": {"query": "latest bollywood songs"}
                },
                {
                    "name": "Play a trailer",
                    "arguments": {"query": "avengers endgame trailer"}
                }
            ]
        )
        
        self.tools["youtube_voice_control"] = MCPTool(
            name="youtube_voice_control",
            description="Control YouTube with voice commands (volume, play, pause, mute)",
            inputSchema={
                "type": "object",
                "properties": {
                    "voice_command": {
                        "type": "string",
                        "description": "Voice command like 'increase volume', 'decrease volume', 'mute', 'unmute', 'play', 'pause'"
                    },
                    "volume_level": {
                        "type": "integer",
                        "description": "Direct volume level (0-100)",
                        "minimum": 0,
                        "maximum": 100
                    }
                }
            },
            examples=[
                {
                    "name": "Increase volume",
                    "arguments": {"voice_command": "increase volume"}
                },
                {
                    "name": "Set volume to 50%",
                    "arguments": {"volume_level": 50}
                }
            ]
        )
        
        self.tools["youtube_play_trending"] = MCPTool(
            name="youtube_play_trending",
            description="Play the most viewed/trending video on YouTube",
            inputSchema={
                "type": "object",
                "properties": {}
            },
            examples=[
                {
                    "name": "Play trending video",
                    "arguments": {}
                }
            ]
        )

        # Scheduling and Alarm Tools
        self.tools["set_daily_schedule"] = MCPTool(
            name="set_daily_schedule",
            description="Set a daily recurring reminder or schedule",
            inputSchema={
                "type": "object",
                "properties": {
                    "time_str": {
                        "type": "string",
                        "description": "Time of day (e.g., '9:00 AM', '14:30')"
                    },
                    "message": {
                        "type": "string",
                        "description": "Message to display at scheduled time"
                    },
                    "user_id": {
                        "type": "string",
                        "description": "User ID for notifications"
                    },
                    "days_of_week": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Days of week (0=Monday, 6=Sunday), null for daily"
                    }
                },
                "required": ["time_str", "message"]
            },
            examples=[
                {
                    "name": "Set daily 9 AM reminder",
                    "arguments": {"time_str": "9:00 AM", "message": "Daily standup meeting"}
                },
                {
                    "name": "Set weekday reminder",
                    "arguments": {"time_str": "17:00", "message": "End of workday", "days_of_week": [0,1,2,3,4]}
                }
            ]
        )

        self.tools["set_alarm"] = MCPTool(
            name="set_alarm",
            description="Set a daily alarm or one-time alarm",
            inputSchema={
                "type": "object",
                "properties": {
                    "time_str": {
                        "type": "string",
                        "description": "Time of day (e.g., '7:00 AM', '14:30')"
                    },
                    "message": {
                        "type": "string",
                        "description": "Alarm message"
                    },
                    "user_id": {
                        "type": "string",
                        "description": "User ID for notifications"
                    },
                    "repeat_daily": {
                        "type": "boolean",
                        "description": "Whether to repeat daily"
                    }
                },
                "required": ["time_str"]
            },
            examples=[
                {
                    "name": "Set daily wake up alarm",
                    "arguments": {"time_str": "7:00 AM", "message": "Wake up!", "repeat_daily": True}
                },
                {
                    "name": "Set one-time alarm",
                    "arguments": {"time_str": "15:30", "message": "Important meeting", "repeat_daily": False}
                }
            ]
        )

        # Browser Tool
        self.tools["open_url"] = MCPTool(
            name="open_url",
            description="Open a URL in the browser",
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "URL to open in the browser"
                    }
                },
                "required": ["url"]
            },
            examples=[
                {
                    "name": "Open YouTube",
                    "arguments": {"url": "https://www.youtube.com"}
                },
                {
                    "name": "Open Google",
                    "arguments": {"url": "https://www.google.com"}
                }
            ]
        )
        
        # Web Search Tool
        self.tools["web_search"] = MCPTool(
            name="web_search",
            description="Search the web for information",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    },
                    "max_results": {
                        "type": "number",
                        "description": "Maximum number of results to return",
                        "default": 5
                    }
                },
                "required": ["query"]
            },
            examples=[
                {
                    "name": "Search for AI news",
                    "arguments": {"query": "latest AI news", "max_results": 5}
                }
            ]
        )
        
        # Gmail Tool
        self.tools["send_email"] = MCPTool(
            name="send_email",
            description="Send an email via Gmail",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_auth_token": {
                        "type": "string",
                        "description": "User authentication token for Gmail access"
                    },
                    "to": {
                        "type": "string",
                        "description": "Recipient email address",
                        "format": "email"
                    },
                    "subject": {
                        "type": "string",
                        "description": "Email subject",
                        "minLength": 1,
                        "maxLength": 200
                    },
                    "body": {
                        "type": "string",
                        "description": "Email body content",
                        "minLength": 1,
                        "maxLength": 10000
                    }
                },
                "required": ["user_auth_token", "to", "subject", "body"]
            },
            examples=[
                {
                    "name": "Send meeting reminder",
                    "arguments": {
                        "user_auth_token": "internal_user123_1234567890",
                        "to": "colleague@example.com",
                        "subject": "Meeting Reminder",
                        "body": "Don't forget about our meeting tomorrow at 3 PM"
                    }
                },
                {
                    "name": "Send project update",
                    "arguments": {
                        "user_auth_token": "internal_user123_1234567890",
                        "to": "team@company.com",
                        "subject": "Weekly Project Update",
                        "body": "Here's the progress update for this week's project milestones."
                    }
                }
            ]
        )
        
        # Calendar Tools
        self.tools["create_event"] = MCPTool(
            name="create_event",
            description="Create a calendar event from natural language request with intelligent parsing",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_auth_token": {
                        "type": "string",
                        "description": "User authentication token for Google Calendar access"
                    },
                    "calendar_request": {
                        "type": "string",
                        "description": "Natural language calendar request (e.g., 'Create an event for next week called Team Sync', 'Schedule a meeting today at 5 PM named Project Review')",
                        "minLength": 1,
                        "maxLength": 500
                    }
                },
                "required": ["user_auth_token", "calendar_request"]
            },
            examples=[
                {
                    "name": "Schedule team meeting for tomorrow",
                    "arguments": {
                        "user_auth_token": "internal_user123_1234567890",
                        "calendar_request": "Create a team meeting for tomorrow at 3 PM called 'Weekly Sync'"
                    }
                },
                {
                    "name": "Create project review for next week",
                    "arguments": {
                        "user_auth_token": "internal_user123_1234567890",
                        "calendar_request": "Schedule a project review for next week named 'Q4 Planning'"
                    }
                },
                {
                    "name": "Schedule meeting today at specific time",
                    "arguments": {
                        "user_auth_token": "internal_user123_1234567890",
                        "calendar_request": "Add a calendar event for today at 5 PM called 'Client Call'"
                    }
                },
                {
                    "name": "Schedule Friday meeting",
                    "arguments": {
                        "user_auth_token": "internal_user123_1234567890",
                        "calendar_request": "Create an event for Friday at 2 PM named 'Team Standup'"
                    }
                }
            ]
        )
        
        self.tools["list_events"] = MCPTool(
            name="list_events",
            description="List calendar events with optional time filtering",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_auth_token": {
                        "type": "string",
                        "description": "User authentication token for Google Calendar access"
                    },
                    "time_min": {
                        "type": "string",
                        "description": "Start time for event search (ISO format, optional)",
                        "format": "date-time"
                    },
                    "time_max": {
                        "type": "string",
                        "description": "End time for event search (ISO format, optional)",
                        "format": "date-time"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of events to return (default: 10)",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 10
                    }
                },
                "required": ["user_auth_token"]
            },
            examples=[
                {
                    "name": "List upcoming events",
                    "arguments": {
                        "user_auth_token": "internal_user123_1234567890",
                        "max_results": 20
                    }
                },
                {
                    "name": "List events for specific date range",
                    "arguments": {
                        "user_auth_token": "internal_user123_1234567890",
                        "time_min": "2024-01-15T00:00:00Z",
                        "time_max": "2024-01-31T23:59:59Z",
                        "max_results": 50
                    }
                }
            ]
        )
        
        self.tools["update_event"] = MCPTool(
            name="update_event",
            description="Update an existing calendar event",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_auth_token": {
                        "type": "string",
                        "description": "User authentication token for Google Calendar access"
                    },
                    "event_id": {
                        "type": "string",
                        "description": "ID of the event to update"
                    },
                    "summary": {
                        "type": "string",
                        "description": "New event title/summary (optional)",
                        "minLength": 1,
                        "maxLength": 200
                    },
                    "description": {
                        "type": "string",
                        "description": "New event description (optional)",
                        "maxLength": 1000
                    },
                    "time_str": {
                        "type": "string",
                        "description": "New time in natural language (optional)",
                        "examples": ["tomorrow at 3 PM", "next week", "Friday at 2 PM"]
                    }
                },
                "required": ["user_auth_token", "event_id"]
            },
            examples=[
                {
                    "name": "Update event title",
                    "arguments": {
                        "user_auth_token": "internal_user123_1234567890",
                        "event_id": "abc123def456",
                        "summary": "Updated Team Meeting"
                    }
                },
                {
                    "name": "Reschedule event",
                    "arguments": {
                        "user_auth_token": "internal_user123_1234567890",
                        "event_id": "abc123def456",
                        "time_str": "next Friday at 2 PM"
                    }
                }
            ]
        )
        
        self.tools["delete_event"] = MCPTool(
            name="delete_event",
            description="Delete a calendar event",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_auth_token": {
                        "type": "string",
                        "description": "User authentication token for Google Calendar access"
                    },
                    "event_id": {
                        "type": "string",
                        "description": "ID of the event to delete"
                    }
                },
                "required": ["user_auth_token", "event_id"]
            },
            examples=[
                {
                    "name": "Delete specific event",
                    "arguments": {
                        "user_auth_token": "internal_user123_1234567890",
                        "event_id": "abc123def456"
                    }
                }
            ]
        )
        
        # Reminder Tool
        self.tools["set_reminder"] = MCPTool(
            name="set_reminder",
            description="Set a reminder",
            inputSchema={
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "Reminder message"
                    },
                    "remind_at": {
                        "type": "string",
                        "description": "When to remind (ISO format or relative time)"
                    }
                },
                "required": ["message", "remind_at"]
            },
            examples=[
                {
                    "name": "Set reminder for meeting",
                    "arguments": {
                        "message": "Call mom",
                        "remind_at": "2024-01-15T18:00:00Z"
                    }
                }
            ]
        )
        
        # File Operations Tool
        self.tools["file_operation"] = MCPTool(
            name="file_operation",
            description="Perform file operations (read, write, create)",
            inputSchema={
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["read", "write", "create", "delete"],
                        "description": "Type of file operation"
                    },
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file"
                    },
                    "content": {
                        "type": "string",
                        "description": "Content to write (for write/create operations)"
                    }
                },
                "required": ["operation", "file_path"]
            },
            examples=[
                {
                    "name": "Create a file",
                    "arguments": {
                        "operation": "create",
                        "file_path": "notes.txt",
                        "content": "Hello, World!"
                    }
                }
            ]
        )
        
        # Shell Command Tool
        self.tools["shell_command"] = MCPTool(
            name="shell_command",
            description="Execute shell commands",
            inputSchema={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute"
                    },
                    "timeout": {
                        "type": "number",
                        "description": "Command timeout in seconds",
                        "default": 30
                    }
                },
                "required": ["command"]
            },
            examples=[
                {
                    "name": "List files",
                    "arguments": {"command": "ls -la"}
                }
            ]
        )
        
        # Universal Browser Automation Tool
        self.tools["browser_automation"] = MCPTool(
            name="browser_automation",
            description="Universal browser automation that handles all types of browser requests with intelligent parsing",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_request": {
                        "type": "string",
                        "description": "Natural language browser request (e.g., 'open youtube', 'search for AI news')",
                        "minLength": 1,
                        "maxLength": 500
                    },
                    "user_auth_token": {
                        "type": "string",
                        "description": "User authentication token (optional for browser automation)"
                    }
                },
                "required": ["user_request"]
            },
            examples=[
                {
                    "name": "Open YouTube",
                    "arguments": {
                        "user_request": "open youtube",
                        "user_auth_token": "internal_user123_1234567890"
                    }
                },
                {
                    "name": "Search for AI news",
                    "arguments": {
                        "user_request": "search for AI news on Google",
                        "user_auth_token": "internal_user123_1234567890"
                    }
                },
                {
                    "name": "Play music on Spotify",
                    "arguments": {
                        "user_request": "play music on spotify",
                        "user_auth_token": "internal_user123_1234567890"
                    }
                },
                {
                    "name": "Shop on Amazon",
                    "arguments": {
                        "user_request": "search for laptops on amazon",
                        "user_auth_token": "internal_user123_1234567890"
                    }
                },
                {
                    "name": "Navigate with maps",
                    "arguments": {
                        "user_request": "navigate to Times Square",
                        "user_auth_token": "internal_user123_1234567890"
                    }
                }
            ]
        )
        
        # Jarvis-like Intelligent Automation Tool
        self.tools["jarvis_automation"] = MCPTool(
            name="jarvis_automation",
            description="Jarvis-like intelligent automation that handles complex multi-step workflows, server integration, and real automation tasks",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_request": {
                        "type": "string",
                        "description": "Complex automation request (e.g., 'open gmail and send hi to john@example.com', 'search for Python tutorials and then play music')",
                        "minLength": 1,
                        "maxLength": 1000
                    },
                    "user_auth_token": {
                        "type": "string",
                        "description": "User authentication token for integrated services"
                    },
                    "user_id": {
                        "type": "string",
                        "description": "User ID for personalization and context"
                    }
                },
                "required": ["user_request"]
            },
            examples=[
                {
                    "name": "Open Gmail and send email",
                    "arguments": {
                        "user_request": "open gmail and send hi to john@example.com",
                        "user_auth_token": "internal_user123_1234567890",
                        "user_id": "user123"
                    }
                },
                {
                    "name": "Multi-step search and play",
                    "arguments": {
                        "user_request": "search for Python tutorials and then play music on spotify",
                        "user_auth_token": "internal_user123_1234567890",
                        "user_id": "user123"
                    }
                },
                {
                    "name": "Complex comparison workflow",
                    "arguments": {
                        "user_request": "find the best deals on amazon and compare with flipkart",
                        "user_auth_token": "internal_user123_1234567890",
                        "user_id": "user123"
                    }
                },
                {
                    "name": "Play trending videos",
                    "arguments": {
                        "user_request": "play trending videos on youtube",
                        "user_auth_token": "internal_user123_1234567890",
                        "user_id": "user123"
                    }
                },
                {
                    "name": "Navigate and search",
                    "arguments": {
                        "user_request": "navigate to Times Square and search for restaurants",
                        "user_auth_token": "internal_user123_1234567890",
                        "user_id": "user123"
                    }
                }
            ]
        )
        
        # Advanced Browser Automation Tools
        self._register_browser_automation_tools()
    
    def _register_browser_automation_tools(self):
        """Register advanced browser automation tools"""
        
        # 1. Navigation & Basic UX
        self.tools["navigate_with_assertions"] = MCPTool(
            name="navigate_with_assertions",
            description="Navigate to URL with comprehensive assertions",
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to navigate to"},
                    "assert_title": {"type": "string", "description": "Expected page title"},
                    "assert_status": {"type": "number", "description": "Expected HTTP status", "default": 200},
                    "wait_for": {"type": "string", "description": "CSS selector to wait for"}
                },
                "required": ["url"]
            },
            examples=[
                {
                    "name": "Navigate with title assertion",
                    "arguments": {"url": "https://example.com", "assert_title": "Example Domain"}
                }
            ]
        )
        
        self.tools["click_with_submenu_check"] = MCPTool(
            name="click_with_submenu_check",
            description="Click element and verify submenu appears",
            inputSchema={
                "type": "object",
                "properties": {
                    "selector": {"type": "string", "description": "CSS selector of element to click"},
                    "submenu_selector": {"type": "string", "description": "CSS selector of expected submenu"}
                },
                "required": ["selector"]
            },
            examples=[
                {
                    "name": "Click menu and check submenu",
                    "arguments": {"selector": ".menu-button", "submenu_selector": ".submenu"}
                }
            ]
        )
        
        # 2. Search & Results
        self.tools["comprehensive_search_test"] = MCPTool(
            name="comprehensive_search_test",
            description="Comprehensive search testing with result validation",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "platform": {"type": "string", "description": "Search platform (google, youtube, bing)", "default": "google"},
                    "max_results": {"type": "number", "description": "Maximum results to return", "default": 10}
                },
                "required": ["query"]
            },
            examples=[
                {
                    "name": "Test Google search",
                    "arguments": {"query": "AI news", "platform": "google", "max_results": 5}
                }
            ]
        )
        
        # 3. Media Playback
        self.tools["comprehensive_media_test"] = MCPTool(
            name="comprehensive_media_test",
            description="Comprehensive media playback testing",
            inputSchema={
                "type": "object",
                "properties": {
                    "platform": {"type": "string", "description": "Media platform (youtube, spotify)", "default": "youtube"},
                    "actions": {"type": "array", "description": "Actions to test", "default": ["play", "pause", "seek", "volume", "captions", "pip"]}
                }
            },
            examples=[
                {
                    "name": "Test YouTube media controls",
                    "arguments": {"platform": "youtube", "actions": ["play", "pause", "seek"]}
                }
            ]
        )
        
        # 4. Forms & Validation
        self.tools["comprehensive_form_test"] = MCPTool(
            name="comprehensive_form_test",
            description="Comprehensive form testing with validation",
            inputSchema={
                "type": "object",
                "properties": {
                    "form_data": {"type": "object", "description": "Form data to submit"},
                    "test_validation": {"type": "boolean", "description": "Test form validation", "default": True}
                },
                "required": ["form_data"]
            },
            examples=[
                {
                    "name": "Test contact form",
                    "arguments": {"form_data": {"name": "John Doe", "email": "john@example.com"}, "test_validation": True}
                }
            ]
        )
        
        # 5. File Operations
        self.tools["comprehensive_file_test"] = MCPTool(
            name="comprehensive_file_test",
            description="Comprehensive file upload/download testing",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to file for upload"},
                    "test_drag_drop": {"type": "boolean", "description": "Test drag & drop functionality", "default": True}
                },
                "required": ["file_path"]
            },
            examples=[
                {
                    "name": "Test file upload",
                    "arguments": {"file_path": "/tmp/test.txt", "test_drag_drop": True}
                }
            ]
        )
        
        # 6. Accessibility Testing
        self.tools["comprehensive_accessibility_test"] = MCPTool(
            name="comprehensive_accessibility_test",
            description="Comprehensive accessibility testing",
            inputSchema={
                "type": "object",
                "properties": {}
            },
            examples=[
                {
                    "name": "Run accessibility tests",
                    "arguments": {}
                }
            ]
        )
        
        # 7. Performance Testing
        self.tools["comprehensive_performance_test"] = MCPTool(
            name="comprehensive_performance_test",
            description="Comprehensive performance testing",
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to test performance for"}
                },
                "required": ["url"]
            },
            examples=[
                {
                    "name": "Test page performance",
                    "arguments": {"url": "https://example.com"}
                }
            ]
        )
        
        # 8. Security Testing
        self.tools["comprehensive_security_test"] = MCPTool(
            name="comprehensive_security_test",
            description="Comprehensive security testing",
            inputSchema={
                "type": "object",
                "properties": {}
            },
            examples=[
                {
                    "name": "Run security tests",
                    "arguments": {}
                }
            ]
        )
        
        # 9. Multi-tab Testing
        self.tools["comprehensive_multi_tab_test"] = MCPTool(
            name="comprehensive_multi_tab_test",
            description="Comprehensive multi-tab testing",
            inputSchema={
                "type": "object",
                "properties": {
                    "urls": {"type": "array", "description": "URLs to open in tabs"}
                },
                "required": ["urls"]
            },
            examples=[
                {
                    "name": "Test multi-tab functionality",
                    "arguments": {"urls": ["https://example.com", "https://google.com"]}
                }
            ]
        )
        
        # 10. Visual Regression Testing
        self.tools["visual_regression_test"] = MCPTool(
            name="visual_regression_test",
            description="Visual regression testing with baseline comparison",
            inputSchema={
                "type": "object",
                "properties": {
                    "baseline_name": {"type": "string", "description": "Name of baseline image"}
                },
                "required": ["baseline_name"]
            },
            examples=[
                {
                    "name": "Visual regression test",
                    "arguments": {"baseline_name": "homepage_baseline"}
                }
            ]
        )
        
        # 11. Browser Features & Permissions
        self.tools["comprehensive_browser_features_test"] = MCPTool(
            name="comprehensive_browser_features_test",
            description="Comprehensive browser features testing",
            inputSchema={
                "type": "object",
                "properties": {}
            },
            examples=[
                {
                    "name": "Test browser features",
                    "arguments": {}
                }
            ]
        )
        
        # 12. Edge Cases & Negative Tests
        self.tools["comprehensive_edge_cases_test"] = MCPTool(
            name="comprehensive_edge_cases_test",
            description="Comprehensive edge cases and negative testing",
            inputSchema={
                "type": "object",
                "properties": {}
            },
            examples=[
                {
                    "name": "Test edge cases",
                    "arguments": {}
                }
            ]
        )
        
        # 13. Complete Test Suite
        self.tools["run_complete_test_suite"] = MCPTool(
            name="run_complete_test_suite",
            description="Run complete browser automation test suite",
            inputSchema={
                "type": "object",
                "properties": {
                    "test_url": {"type": "string", "description": "URL to test"},
                    "test_data": {"type": "object", "description": "Test data for forms and searches"}
                },
                "required": ["test_url"]
            },
            examples=[
                {
                    "name": "Run complete test suite",
                    "arguments": {
                        "test_url": "https://example.com",
                        "test_data": {"search_query": "test", "form_data": {"name": "Test"}}
                    }
                }
            ]
        )
    
    def get_tool(self, name: str) -> MCPTool:
        """Get a tool by name"""
        return self.tools.get(name)
    
    def list_tools(self) -> List[MCPTool]:
        """List all available tools"""
        return list(self.tools.values())
    
    def get_tool_names(self) -> List[str]:
        """Get list of all tool names"""
        return list(self.tools.keys())
    
    def tool_exists(self, name: str) -> bool:
        """Check if a tool exists"""
        return name in self.tools

# Global registry instance
tool_registry = MCPToolRegistry()
