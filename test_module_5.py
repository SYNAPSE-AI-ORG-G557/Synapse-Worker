import asyncio
import os
import sys
import time
import logging
import json
from datetime import datetime
from typing import List

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Ensure 'src' is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from services.real.real_ml import RealMLService  # Import the API-only service

class TestRunner:
    """Enhanced test runner with performance metrics and reporting"""
    def __init__(self):
        self.results = []
        self.metrics = {
            "total_cases": 0,
            "passed_cases": 0,
            "total_time": 0,
            "avg_time": 0,
            "start_time": 0
        }
        
    def generate_test_cases(self):
    
     return[
        # --- Original Functional Test Cases (1-15) ---
        {
            "id": 1,
            "query": "What is the project deadline?",
            "context": [
                {"source": "Project Plan", "content": "The project deadline is August 30, 2025."},
                {"source": "Team Notes", "content": "Final submission must be before 5 PM on the deadline date."},
            ],
            "expected": ["August 30, 2025", "5 PM"]
        },
        {
            "id": 2,
            "query": "Summarize the discussion about AI assistant architecture.",
            "context": [
                {
                    "source": "Meeting Notes",
                    "content": """The AI assistant should support three roles: child, parent, 
                    and admin. It must handle emotion/context analysis, multi-level memory 
                    (Redis, PostgreSQL, Neo4j), and real-time FastAPI + WebSocket backend. 
                    Deployment must use Docker + CI/CD, with monitoring via ELK and security 
                    using AES-256."""
                }
            ],
            "expected": ["child, parent, admin", "Redis", "PostgreSQL", "Neo4j"]
        },
        {
            "id": 3,
            "query": "Who are the key team members working on backend and workers?",
            "context": [
                {
                    "source": "Team Assignments",
                    "content": """Vikram is handling FastAPI backend and Celery worker 
                    integration. Other members are focusing on frontend, database, and orchestration. 
                    Vikram owns the worker + backend unification plan."""
                }
            ],
            "expected": ["Vikram"]
        },
        {
            "id": 4,
            "query": "Explain in one sentence what our AI assistant is doing overall.",
            "context": [
                {
                    "source": "Project Overview",
                    "content": """The AI assistant is designed as a modular monolith with 
                    integrated API and worker pipelines, combining context retention, emotion 
                    detection, and LLM capabilities for multi-role usage."""
                }
            ],
            "expected": ["modular monolith", "context retention", "emotion detection"]
        },
        {
            "id": 5,
            "query": "Summarize the key design decisions for the AI assistant in bullet points.",
            "context": [
                {
                    "source": "Technical Design",
                    "content": """The AI assistant will follow a modular monolith approach. 
                    FastAPI serves as the backend, with WebSocket support for real-time communication. 
                    Redis is used for short-term memory (STM) and Pub/Sub channels. 
                    PostgreSQL with pgvector is the long-term memory (LTM) store. 
                    Neo4j powers the knowledge graph for entity-relationship reasoning.

                    Celery workers handle background tasks, separated into CPU and GPU queues. 
                    GPU workers will focus on embedding generation and model inference, while CPU 
                    workers handle lighter orchestration tasks. Docker is used for deployment, 
                    with CI/CD pipelines ensuring continuous delivery.

                    The system supports three user roles: child, parent, and admin. Security will 
                    be enforced with AES-256 encryption, JWT-based authentication, and role-based 
                    access control. ELK stack is used for monitoring and observability."""
                }
            ],
            "expected": ["modular monolith", "Redis", "PostgreSQL", "Neo4j", "Celery", "Docker"]
        },
        {
            "id": 6,
            "query": "What is the project deadline and submission cutoff time?",
            "context": [
                {
                    "source": "Official Plan",
                    "content": """The official project deadline is August 30, 2025. 
                    Submissions must be made before 5 PM IST."""
                },
                {
                    "source": "Draft Document",
                    "content": """Some earlier drafts mentioned September 1, 2025, 
                    but this was later corrected in the official communication."""
                },
                {
                    "source": "Slack Notes",
                    "content": """There is also a note in the internal Slack thread that said 
                    'upload before midnight,' but that was not confirmed in the final version."""
                },
            ],
            "expected": ["August 30, 2025", "5 PM IST"]
        },
        {
            "id": 7,
            "query": "Who is responsible for backend, workers, and deployment?",
            "context": [
                {
                    "source": "Team Roles",
                    "content": """Vikram is responsible for integrating FastAPI with Redis, 
                    PostgreSQL, and Celery workers. He also owns the backend + worker 
                    unification plan. 
                    Akhil focuses on the frontend (React + Tailwind) and CI/CD pipeline integration.
                    Sonia manages infrastructure, including Dockerfiles, GPU worker setup, 
                    and orchestration in Kubernetes.
                    Raj handles database migrations, schema evolution, and ensuring PostgreSQL 
                    with pgvector runs optimally."""
                }
            ],
            "expected": ["Vikram", "Sonia"]
        },
        {
            "id": 8,
            "query": "Summarize both the technical stack and the team responsibilities in one paragraph.",
            "context": [
                {
                    "source": "Mixed Context",
                    "content": """The AI assistant is being built as a modular monolith with 
                    FastAPI backend, Redis for caching and STM, PostgreSQL + pgvector for LTM, 
                    and Neo4j for graph reasoning. Celery workers are separated into CPU and GPU tasks. 
                    Deployment is containerized with Docker, managed by CI/CD pipelines, and secured 
                    using AES-256 encryption and JWT-based authentication. ELK provides monitoring.

                    Vikram is the lead for backend + worker integration. Sonia handles Docker, infra, 
                    and GPU pipeline. Akhil develops the React frontend and integrates CI/CD. 
                    Raj manages PostgreSQL, migrations, and vector indexing. The deadline is 
                    August 30, 2025, with submission before 5 PM.

                    Outside of work, the team often plays badminton in the evenings and sometimes 
                    discusses ideas over chai breaks."""
                }
            ],
            "expected": ["FastAPI", "Redis", "PostgreSQL", "Neo4j", "Vikram", "Sonia", "Akhil", "Raj"]
        },
        {
            "id": 9,
            "query": "How do we handle user authentication?",
            "context": [
                {
                    "source": "Security Design", 
                    "content": "Authentication uses JWT tokens with role-based access control. " 
                                "Tokens expire after 24 hours and contain user roles (child/parent/admin)."
                }
            ],
            "expected": ["JWT", "authentication", "role-based"]
        },
        {
            "id": 10,
            "query": "What happens if I submit after 5 PM on August 30?",
            "context": [
                {
                    "source": "Submission Policy",
                    "content": "Late submissions after 5 PM IST on August 30, 2025 will be penalized 10% per day."
                },
                {
                    "source": "Slack Discussion",
                    "content": "Vikram mentioned in Slack: 'We might allow 1-hour grace period if notified in advance'"
                }
            ],
            "expected": ["penalized", "10%", "grace period"]
        },
        {
            "id": 11,
            "query": "Explain the GPU worker setup",
            "context": [
                {
                    "source": "Infrastructure Docs",
                    "content": "GPU workers use NVIDIA T4 GPUs with CUDA 12.1. " 
                                "They handle embedding generation (text2vec) and LLM inference."
                },
                {
                    "source": "Sonia's Notes",
                    "content": "GPU workers auto-scale based on Celery queue length. " 
                                "Minimum 1 instance, max 8 during peak hours."
                }
            ],
            "expected": ["NVIDIA", "GPU", "auto-scale", "embedding"]
        },
        {
            "id": 12,
            "query": "How does the knowledge graph work?",
            "context": [
                {
                    "source": "Neo4j Implementation",
                    "content": "Neo4j stores entity-relationships using Cypher queries. " 
                                "Nodes represent users/concepts, edges show relationships with timestamps."
                }
            ],
            "expected": ["Neo4j", "knowledge graph", "Cypher", "relationships"]
        },
        {
            "id": 13,
            "query": "What monitoring tools do we use?",
            "context": [
                {
                    "source": "Observability Spec",
                    "content": "ELK stack: Elasticsearch for logs, Logstash for processing, Kibana for visualization. "
                                "Alerts trigger at 80% CPU or 5xx errors."
                }
            ],
            "expected": ["ELK", "Elasticsearch", "Kibana", "monitoring"]
        },
        {
            "id": 14,
            "query": "Who handles database performance optimization?",
            "context": [
                {
                    "source": "Team Responsibilities",
                    "content": "Raj is responsible for PostgreSQL performance tuning and query optimization. "
                                "He also manages the pgvector indexes for efficient similarity search."
                }
            ],
            "expected": ["Raj", "PostgreSQL", "optimization"]
        },
        {
            "id": 15,
            "query": "What security measures are implemented?",
            "context": [
                {
                    "source": "Security Documentation",
                    "content": "All data is encrypted at rest using AES-256. In transit, we use TLS 1.3. "
                                "Authentication is handled via JWT with RBAC. Regular security audits are conducted."
                }
            ],
            "expected": ["AES-256", "TLS", "JWT", "RBAC"]
        },

        # --- NEW: User Behavior & "Long Tail" Test Cases (16-18) ---
        {
            "id": 16,
            "query": "tell me about the project", # Vague query
            "context": [
                {
                    "source": "Project Overview",
                    "content": """The AI assistant is designed as a modular monolith with 
                    integrated API and worker pipelines, combining context retention, emotion 
                    detection, and LLM capabilities for multi-role usage."""
                }
            ],
            "expected": ["modular monolith", "context retention", "LLM"]
        },
        {
            "id": 17,
            "query": "Wha is the projcet dealine?", # Query with typos
            "context": [
                {"source": "Project Plan", "content": "The project deadline is August 30, 2025."},
            ],
            "expected": ["August 30, 2025"]
        },
        {
            "id": 18,
            "query": "Who is in charge of deployment and what is the deadline?", # Compound question
            "context": [
                {"source": "Team Roles", "content": "Sonia manages infrastructure, including Dockerfiles and deployment."},
                {"source": "Project Plan", "content": "The final deadline is August 30, 2025."},
            ],
            "expected": ["Sonia", "August 30, 2025"]
        },

        # --- NEW: System Edge Cases (19-21) ---
        {
            "id": 19,
            "query": "What is the project deadline?", # Query with empty context
            "context": [],
            "expected": ["don't know", "no context", "cannot find"] # Expecting a graceful failure
        },
        {
            "id": 20,
            "query": "What is the project deadline?", # Query with irrelevant context
            "context": [
                {"source": "Recipe Book", "content": "To make a delicious cake, you need flour, sugar, and eggs."}
            ],
            "expected": ["don't know", "no context", "cannot find"] # Expecting a graceful failure
        },
        {
            "id": 21,
            "query": "Find the name of the person responsible for the database.", # Needle in a haystack
            "context": [
                {"source": "Long Document", "content": "Lorem ipsum... " * 500 + 
                "The database is managed by Raj. " + "Dolor sit amet... " * 500}
            ],
            "expected": ["Raj"]
        },
    ]

    async def run(self):
        """Execute comprehensive test suite"""
        logger.info("🚀 Starting Enhanced Module 5 Test Suite")
        self.metrics["start_time"] = time.time()
        
        # ONLY CHANGE NEEDED: Remove device and use_api parameters
        api_key = os.getenv("GEMINI_API_KEY", "AIzaSyCsrgWXSXKL6rAXwV7Dnfj6zT2G3PlgrBw")
        
        if not api_key:
            logger.error("❌ GEMINI_API_KEY environment variable required")
            return
            
        # Initialize service with ONLY api_key parameter
        service = RealMLService(api_key=api_key)
        test_cases = self.generate_test_cases()
        self.metrics["total_cases"] = len(test_cases)
        
        for case in test_cases:
            logger.info(f"\n🔹 Test Case #{case['id']}: {case['query']}")
            logger.info(f"📄 Context Sources: {', '.join([c['source'] for c in case['context']])}")
            
            start_time = time.time()
            try:
                response = await service.synthesize_response_from_context(
                    case["query"], 
                    case["context"]
                )
                elapsed = time.time() - start_time
                self.metrics["total_time"] += elapsed
                
                # Evaluate response
                passed = self._evaluate_response(response, case["expected"])
                status = "PASSED" if passed else "FAILED"
                if passed:
                    self.metrics["passed_cases"] += 1
                
                self.results.append({
                    "id": case["id"],
                    "query": case["query"],
                    "response": response,
                    "status": status,
                    "time": f"{elapsed:.2f}s",
                    "passed": passed
                })
                
                logger.info(f"⏱️ Time: {elapsed:.2f}s | Status: {status}")
                logger.info(f"💬 Response: {response[:100]}{'...' if len(response)>100 else ''}")
                
            except Exception as e:
                elapsed = time.time() - start_time
                self.results.append({
                    "id": case["id"],
                    "query": case["query"],
                    "response": f"❌ EXCEPTION: {str(e)}",
                    "status": "ERROR",
                    "time": f"{elapsed:.2f}s",
                    "passed": False
                })
                logger.error(f"Test case failed: {str(e)}")
            
            logger.info("-" * 80)
        
        self._generate_report()

    def _evaluate_response(self, response: str, expected: List[str]) -> bool:
        """Check if response contains essential expected terms"""
        response_lower = response.lower()
        matches = sum(1 for term in expected if term.lower() in response_lower)
        return matches / len(expected) >= 0.7  # 70% match required

    def _generate_report(self):
        """Generate detailed test report"""
        self.metrics["avg_time"] = self.metrics["total_time"] / self.metrics["total_cases"]
        pass_rate = (self.metrics["passed_cases"] / self.metrics["total_cases"]) * 100
        total_time = time.time() - self.metrics["start_time"]
        
        print("\n" + "="*60)
        print("🔥 TEST SUITE REPORT")
        print("="*60)
        print(f"✅ Passed: {self.metrics['passed_cases']}/{self.metrics['total_cases']} ({pass_rate:.1f}%)")
        print(f"⏱️ Total Time: {total_time:.2f}s | Avg/Test: {self.metrics['avg_time']:.2f}s")
        print("\n📊 Performance Metrics:")
        print(f"- Response Generation: {self.metrics['total_time']:.2f}s")
        print(f"- Test Execution: {total_time:.2f}s")
        
        print("\n🔍 Detailed Results:")
        for result in self.results:
            status_icon = "✅" if result["passed"] else "❌"
            print(f"{status_icon} #{result['id']} [{result['status']}] ({result['time']})")
            print(f"   Q: {result['query']}")
            print(f"   A: {result['response'][:100]}{'...' if len(result['response'])>100 else ''}")
            print("-" * 50)
        
        # Generate JSON report
        report = {
            "timestamp": datetime.utcnow().isoformat(),
            "metrics": self.metrics,
            "results": self.results,
            "pass_rate": pass_rate
        }
        
        with open("module_5_test_report.json", "w") as f:
            json.dump(report, f, indent=2)
            
        print("\n📄 Full report saved to: module_5_test_report.json")
        print("="*60)
        print("🧪 TEST SUITE COMPLETE 🧪")


if __name__ == "__main__":
    runner = TestRunner()
    asyncio.run(runner.run())