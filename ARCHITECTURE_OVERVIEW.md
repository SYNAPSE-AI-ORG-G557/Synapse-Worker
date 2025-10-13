# Synapse AI Architecture Overview

## System Architecture

The Synapse AI system is a distributed microservices architecture built with Docker containers, designed for scalable AI-powered task processing and user interaction.

### Core Components

#### 1. **Frontend (React + Vite)**
- **Location**: `Synapse-Frontend/`
- **Technology**: React 18, Vite, Tailwind CSS
- **Purpose**: User interface for chat interactions and system management
- **Key Features**:
  - Real-time chat interface
  - Voice input capabilities
  - Profile management
  - Dashboard and analytics

#### 2. **Backend API (FastAPI)**
- **Location**: `Synapse-Backend/`
- **Technology**: FastAPI, SQLAlchemy, PostgreSQL
- **Purpose**: REST API and WebSocket server for real-time communication
- **Key Features**:
  - User authentication and management
  - WebSocket connections for real-time chat
  - Database operations
  - Job orchestration

#### 3. **Worker System (Celery)**
- **Location**: `Synapse-Worker/`
- **Technology**: Celery, Redis, Python
- **Purpose**: Distributed task processing with specialized workers
- **Worker Types**:
  - **GPU Workers**: Heavy ML tasks (embeddings, LLM inference, OCR, STT)
  - **CPU Heavy Workers**: Complex processing tasks
  - **CPU Light Workers**: Quick tasks and orchestration

#### 4. **MCP Gateway (Model Context Protocol)**
- **Location**: `Synapse-Worker/src/mcp_gateway/`
- **Technology**: FastAPI, JSON-RPC
- **Purpose**: Unified interface for external tool integration
- **Key Features**:
  - JSON-RPC protocol implementation
  - Tool registry and management
  - Result caching with TTL
  - Health monitoring

#### 5. **Tooling Engine**
- **Location**: `Tooling_Engine/`
- **Technology**: Python, MCP servers
- **Purpose**: External tool integration and automation
- **Available Tools**:
  - Weather service
  - Browser automation
  - Web search
  - Gmail integration
  - Google Calendar
  - File operations
  - Shell commands
  - Reminders

#### 6. **Infrastructure**
- **Location**: `Synapse-Infra/`
- **Technology**: Docker Compose, PostgreSQL, Redis, Qdrant
- **Purpose**: Container orchestration and data storage
- **Services**:
  - PostgreSQL with pgvector extension
  - Redis for caching and message queuing
  - Qdrant vector database
  - Nginx reverse proxy

## Data Flow Architecture

### 1. **User Interaction Flow**
```
User → Frontend → Backend API → WebSocket → Worker System → MCP Gateway → External Tools
```

### 2. **Task Processing Flow**
```
1. User sends message via Frontend
2. Backend receives message and creates job
3. Backend sends task to appropriate worker queue
4. Worker processes task (CPU/GPU based on complexity)
5. Worker may call MCP Gateway for external tools
6. MCP Gateway routes to appropriate tool service
7. Results are cached and returned
8. Backend sends response back to user via WebSocket
```

### 3. **Memory and Context Management**
```
User Query → LLM Router → Memory Retrieval (RAG) → Context Synthesis → Response Generation
```

## MCP Gateway Integration

### Purpose
The MCP Gateway serves as a unified interface for all external tool interactions, providing:
- **Standardized Protocol**: JSON-RPC for consistent tool communication
- **Caching Layer**: TTL-based result caching for performance
- **Tool Registry**: Centralized management of available tools
- **Health Monitoring**: Real-time status of tool services

### Tool Integration
Each tool service exposes a REST API that the MCP Gateway can call:
- **Weather Service**: `http://weather_server:8006/execute/get_weather`
- **Browser Service**: `http://browser_server:8005/execute/open_url`
- **Web Search**: `http://web_search_server:8007/execute/search`
- **Gmail**: `http://gmail_server:8008/execute/send_email`
- **Calendar**: `http://google_calendar_server:8009/execute/create_event`
- **File Operations**: `http://file_access_server:8011/execute/file_operation`
- **Shell Commands**: `http://shell_server:8012/execute/shell_command`

### Caching Strategy
- **Weather Data**: 5 minutes TTL
- **Web Search**: 10 minutes TTL
- **File Operations**: 1 minute TTL
- **No Cache**: Browser operations, emails, calendar events, reminders, shell commands

## Worker System Architecture

### Queue Management
- **GPU Queue**: Heavy ML tasks (embeddings, LLM inference, OCR, STT)
- **CPU Heavy Queue**: Complex processing tasks
- **CPU Light Queue**: Quick tasks, orchestration, and routing

### Task Types
1. **Direct LLM Tasks**: Simple queries that can be answered directly
2. **Memory Retrieval**: RAG-based information retrieval
3. **Information Synthesis**: Combining multiple sources of information
4. **Tool Execution**: External tool integration via MCP Gateway
5. **Automation Workflows**: Multi-step automated processes

### ML Service Integration
- **GPU Workers**: Full ML service with embeddings, LLM, OCR, STT
- **CPU Workers**: Lightweight service for basic operations
- **Context Management**: Proper async context management for ML services

## Database Architecture

### PostgreSQL (Primary Database)
- **User Management**: Authentication, profiles, preferences
- **Conversation History**: Chat messages and context
- **Job Management**: Task tracking and status
- **Vector Storage**: pgvector extension for embeddings

### Redis (Caching & Messaging)
- **Message Queue**: Celery task distribution
- **Session Storage**: User session management
- **Result Backend**: Task result caching
- **Real-time Data**: WebSocket connection management

### Qdrant (Vector Database)
- **Memory Storage**: Long-term memory embeddings
- **Semantic Search**: RAG-based information retrieval
- **Context Management**: Conversation context vectors

## Security & Performance

### Security Features
- **Authentication**: JWT-based user authentication
- **CORS**: Configured for cross-origin requests
- **Input Validation**: Pydantic models for data validation
- **Rate Limiting**: Built into FastAPI and Celery

### Performance Optimizations
- **Async Processing**: Full async/await support
- **Connection Pooling**: Database and Redis connection pooling
- **Caching**: Multi-layer caching (Redis, MCP Gateway, Browser)
- **Load Balancing**: Multiple worker processes
- **Resource Isolation**: Separate containers for different services

## Deployment Architecture

### Docker Compose Services
```yaml
services:
  - frontend: React application
  - backend: FastAPI server
  - synapse-worker-cpu: CPU worker processes
  - worker-gpu: GPU worker processes
  - synapse-beat: Celery beat scheduler
  - mcp_gateway: MCP protocol gateway
  - orchestrator: LLM orchestration service
  - postgres: Primary database
  - redis: Caching and messaging
  - qdrant: Vector database
  - nginx: Reverse proxy
```

### Environment Configuration
- **Development**: `docker-compose.dev.yml`
- **Production**: `docker-compose.yml`
- **Optimized**: Minimal resource usage configurations

## Monitoring & Observability

### Logging
- **Structured Logging**: JSON-formatted logs with context
- **Log Levels**: DEBUG, INFO, WARNING, ERROR
- **Context Variables**: Job ID, task ID, user ID tracking

### Health Checks
- **Service Health**: HTTP health check endpoints
- **Database Health**: Connection and query health
- **Worker Health**: Process and queue monitoring
- **Tool Health**: MCP Gateway tool status monitoring

### Metrics
- **Task Processing**: Success/failure rates, processing times
- **Resource Usage**: CPU, memory, GPU utilization
- **Cache Performance**: Hit rates, TTL effectiveness
- **User Engagement**: Active users, message volumes

## Error Handling & Resilience

### Task Resilience
- **Retry Logic**: Configurable retry attempts with backoff
- **Dead Letter Queue**: Failed task handling
- **Circuit Breakers**: Service failure protection
- **Graceful Degradation**: Fallback mechanisms

### Data Consistency
- **Transaction Management**: Database transaction handling
- **Session Management**: Proper connection lifecycle
- **Cache Invalidation**: TTL-based cache management
- **State Synchronization**: Cross-service state consistency

## Future Enhancements

### Planned Features
1. **Advanced Caching**: Redis Cluster for distributed caching
2. **Auto-scaling**: Dynamic worker scaling based on load
3. **Multi-tenancy**: Isolated environments for different users
4. **Advanced Analytics**: Detailed usage and performance metrics
5. **Plugin System**: Dynamic tool registration and management

### Scalability Considerations
- **Horizontal Scaling**: Multiple worker instances
- **Database Sharding**: Partitioned data storage
- **CDN Integration**: Static asset delivery
- **Microservice Decomposition**: Further service separation

This architecture provides a robust, scalable foundation for AI-powered applications with comprehensive tool integration and real-time user interaction capabilities.
