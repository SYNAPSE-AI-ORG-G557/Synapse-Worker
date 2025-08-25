# Create this file at: Synapse-Worker/test_integration_rag_retrieval.py
import asyncio
import os
import sys
import uuid
import time
import json
from typing import List, Dict, Any
from dataclasses import dataclass, asdict

# Allow this script to find the 'src' directory
# Make sure the path is correct for your project structure
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.services.real.real_ml import RealMLService
from src.services.real.vector_store_service import VectorStoreService
from src.db.session import AsyncSessionFactory
from src.db.models import User

@dataclass
class PerformanceMetrics:
    embedding_time: float
    storage_time: float
    query_time: float
    retrieval_time: float
    llm_synthesis_time: float  # NEW: Time for LLM to synthesize response
    total_time: float
    embedding_dimension: int
    top_k_results: int
    similarity_scores: List[float]

@dataclass
class TestCase:
    name: str
    document: str
    query: str
    expected_keywords: List[str]
    expected_llm_keywords: List[str]  # NEW: Keywords we expect in LLM response
    description: str

class RAGTester:
    def __init__(self, user_id: uuid.UUID):
        self.user_id = user_id
        # Initialize ML service with API key for LLM synthesis
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is required")
        self.ml_service = RealMLService(device="cpu", use_api=True, api_key=api_key)
        self.test_results = []
        self.performance_metrics = []

    def create_test_cases(self) -> List[TestCase]:
        """Define comprehensive test cases for RAG system with LLM validation"""
        return [
            TestCase(
                name="Project Deadline Test",
                document="The final project deadline is August 30, 2025, and submissions must be made before 5 PM.",
                query="When is the final submission due?",
                expected_keywords=["August 30, 2025"],
                expected_llm_keywords=["August 30", "2025", "5 PM"],
                description="Basic date retrieval test with LLM synthesis"
            ),
            TestCase(
                name="Technical Documentation Test",
                document="To configure the API endpoint, set the BASE_URL environment variable to https://api.example.com/v1 and ensure SSL certificates are properly installed.",
                query="How do I configure the API endpoint?",
                expected_keywords=["BASE_URL", "environment variable", "https://api.example.com/v1"],
                expected_llm_keywords=["BASE_URL", "environment variable", "https://api.example.com/v1", "SSL"],
                description="Technical configuration retrieval with LLM explanation"
            ),
            TestCase(
                name="Meeting Notes Test",
                document="Team meeting on March 15th discussed the new authentication system. John will implement OAuth 2.0 by next Friday. Sarah will handle database migrations.",
                query="Who is working on authentication?",
                expected_keywords=["John", "OAuth 2.0"],
                expected_llm_keywords=["John", "OAuth 2.0", "authentication"],
                description="Personnel assignment retrieval with LLM synthesis"
            ),
            TestCase(
                name="Policy Information Test",
                document="Company policy states that remote work is allowed up to 3 days per week. Employees must be in office on Tuesdays and Thursdays for team collaboration.",
                query="What are the remote work guidelines?",
                expected_keywords=["3 days per week", "Tuesdays", "Thursdays"],
                expected_llm_keywords=["3 days", "week", "Tuesdays", "Thursdays", "remote work"],
                description="Policy details retrieval with LLM explanation"
            ),
            TestCase(
                name="Complex Technical Test",
                document="The microservice architecture uses Docker containers with Kubernetes orchestration. Each service has its own PostgreSQL database instance. Redis is used for caching with a 24-hour TTL.",
                query="What caching solution do we use?",
                expected_keywords=["Redis", "24-hour TTL"],
                expected_llm_keywords=["Redis", "caching", "24-hour", "TTL"],
                description="Complex technical architecture query with LLM synthesis"
            ),
            TestCase(
                name="Numerical Data Test",
                document="Q1 revenue was $2.5 million, representing a 15% increase from last quarter. Customer acquisition cost decreased to $45 per user.",
                query="What was the customer acquisition cost?",
                expected_keywords=["$45", "per user"],
                expected_llm_keywords=["$45", "per user", "customer acquisition"],
                description="Numerical data extraction with LLM formatting"
            ),
            TestCase(
                name="Multi-step Process Test",
                document="To deploy the application: 1) Run tests with 'npm test', 2) Build with 'npm run build', 3) Deploy to staging with 'npm run deploy:staging', 4) After approval, deploy to production with 'npm run deploy:prod'.",
                query="What are the deployment steps?",
                expected_keywords=["npm test", "npm run build", "deploy:staging", "deploy:prod"],
                expected_llm_keywords=["npm test", "npm run build", "staging", "production", "deploy"],
                description="Process sequence retrieval with LLM structuring"
            ),
            TestCase(
            name="Causal Relationship Test",
            document="The Q3 marketing campaign, 'Summer Splash', was a success, leading to a 20% increase in user sign-ups. However, this surge in traffic caused intermittent server outages on October 5th.",
            query="Why were there server outages in early October?",
            expected_keywords=["surge in traffic", "server outages", "October 5th", "marketing campaign"],
            expected_llm_keywords=["marketing campaign", "increase", "sign-ups", "surge", "traffic", "caused", "outages"],
            description="Tests the ability to identify and explain a cause-and-effect relationship from the text."
            ),
            TestCase(
                name="Conditional Logic Test",
                document="All employees are eligible for the annual bonus, provided they have been with the company for at least six months as of the payout date, Dec 1st. Employees who joined after June 1st, 2025, will receive their bonus in the next fiscal year.",
                query="An employee started on July 15th, 2025. When do they get their bonus?",
                expected_keywords=["June 1st, 2025", "next fiscal year", "bonus"],
                expected_llm_keywords=["July 15th", "after June 1st", "next fiscal year", "not eligible", "six months"],
                description="Tests understanding of conditional logic and date-based rules to determine an outcome."
            ),
            TestCase(
                name="Multi-Fact Synthesis Test",
                document="Project Alpha is managed by David Chen. The lead developer for all projects based in the London office is Susan Reid. David Chen's team is located in the London office.",
                query="Who is the lead developer for Project Alpha?",
                expected_keywords=["Project Alpha", "David Chen", "London office", "Susan Reid"],
                expected_llm_keywords=["Susan Reid", "Project Alpha", "David Chen", "London"],
                description="Requires synthesizing multiple separate facts (Project Manager -> Location -> Lead Developer) to infer a relationship."
            ),
            TestCase(
                name="Exception Handling Test",
                document="Standard data backups run daily at 2:00 AM. However, the main database server, DB-01, is excluded from this schedule due to its custom maintenance window. DB-01 is backed up manually on Sundays.",
                query="Is the DB-01 server backed up at 2:00 AM on Tuesday?",
                expected_keywords=["DB-01", "excluded", "manually on Sundays", "daily at 2:00 AM"],
                expected_llm_keywords=["No", "DB-01", "excluded", "Sundays"],
                description="Tests the ability to identify a general rule and a specific exception to it."
            ),
            TestCase(
                name="Comparative Analysis Test",
                document="The 'Basic' subscription plan costs $10/month and includes 5GB of storage. The 'Pro' plan costs $25/month, includes 50GB of storage, and adds priority support. The 'Basic' plan uses standard email support.",
                query="What are the main differences between the Basic and Pro plans?",
                expected_keywords=["Basic", "Pro", "$10", "$25", "5GB", "50GB", "priority support"],
                expected_llm_keywords=["cost", "storage", "support", "$15", "45GB", "priority"],
                description="Tests the ability to compare two entities and synthesize their differences from the text."
            ),
            TestCase(
                name="Indirect Reference Test",
                document="The security team completed their audit of the new login module. They found a critical vulnerability and recommended deploying patch v2.1.4 immediately. The deployment was completed by the infrastructure team yesterday.",
                query="What did the infrastructure team deploy yesterday?",
                expected_keywords=["infrastructure team", "yesterday", "patch v2.1.4"],
                expected_llm_keywords=["patch v2.1.4", "vulnerability", "security team"],
                description="Tests if the model can resolve an indirect reference ('the deployment' refers to the patch)."
            ),
            TestCase(
                name="Error Resolution Test",
                document="If you encounter 'Connection timeout' error, check network connectivity first. If that fails, verify firewall settings allow port 443. Contact IT if the issue persists.",
                query="How to fix connection timeout errors?",
                expected_keywords=["network connectivity", "firewall", "port 443"],
                expected_llm_keywords=["network connectivity", "firewall", "port 443", "connection timeout"],
                description="Troubleshooting information retrieval with LLM guidance"
            )
        ]

    async def measure_embedding_performance(self, text: str) -> tuple[List[float], float]:
        """Measure embedding generation performance"""
        start_time = time.perf_counter()
        embedding = await self.ml_service.generate_embedding(text)
        end_time = time.perf_counter()
        
        embedding_time = end_time - start_time
        return embedding, embedding_time

    async def measure_storage_performance(self, vector_store, content: str, embedding: List[float]) -> float:
        """Measure vector storage performance"""
        start_time = time.perf_counter()
        await vector_store.add_memory(
            user_id=self.user_id,
            content=content,
            embedding=embedding
        )
        end_time = time.perf_counter()
        
        return end_time - start_time

    async def measure_retrieval_performance(self, vector_store, query_embedding: List[float], top_k: int = 3) -> tuple[List[Any], float]:
        """Measure retrieval performance"""
        start_time = time.perf_counter()
        retrieved_memories = await vector_store.query_memories(
            user_id=self.user_id,
            query_embedding=query_embedding,
            top_k=top_k
        )
        end_time = time.perf_counter()
        
        return retrieved_memories, end_time - start_time

    async def measure_llm_synthesis_performance(self, query: str, context_chunks: List[str]) -> tuple[str, float]:
        """NEW: Measure LLM synthesis performance"""
        start_time = time.perf_counter()
        response = await self.ml_service.synthesize_response_from_context(query, context_chunks)
        end_time = time.perf_counter()
        
        synthesis_time = end_time - start_time
        # Extract text from LLMResult object if needed
        response_text = response.text if hasattr(response, 'text') else str(response)
        return response_text, synthesis_time

    def validate_retrieval_results(self, test_case: TestCase, retrieved_memories: List[Any]) -> Dict[str, Any]:
        """Validate retrieval results against expected keywords"""
        if not retrieved_memories:
            return {
                "passed": False,
                "reason": "No memories retrieved",
                "found_keywords": [],
                "missing_keywords": test_case.expected_keywords
            }

        top_result = retrieved_memories[0]
        content = top_result.content.lower()
        
        found_keywords = []
        missing_keywords = []
        
        for keyword in test_case.expected_keywords:
            if keyword.lower() in content:
                found_keywords.append(keyword)
            else:
                missing_keywords.append(keyword)
        
        passed = len(missing_keywords) == 0
        
        return {
            "passed": passed,
            "reason": "All keywords found" if passed else f"Missing keywords: {missing_keywords}",
            "found_keywords": found_keywords,
            "missing_keywords": missing_keywords,
            "retrieved_content": top_result.content,
            "similarity_score": getattr(top_result, 'similarity_score', 'N/A')
        }

    def validate_llm_response(self, test_case: TestCase, llm_response: str) -> Dict[str, Any]:
        """NEW: Validate LLM response against expected keywords"""
        response_lower = llm_response.lower()
        
        found_keywords = []
        missing_keywords = []
        
        for keyword in test_case.expected_llm_keywords:
            if keyword.lower() in response_lower:
                found_keywords.append(keyword)
            else:
                missing_keywords.append(keyword)
        
        passed = len(missing_keywords) == 0
        
        return {
            "passed": passed,
            "reason": "All LLM keywords found" if passed else f"Missing LLM keywords: {missing_keywords}",
            "found_keywords": found_keywords,
            "missing_keywords": missing_keywords,
            "response_length": len(llm_response),
            "response_preview": llm_response[:200] + "..." if len(llm_response) > 200 else llm_response
        }

    async def run_single_test(self, test_case: TestCase, vector_store) -> Dict[str, Any]:
        """Run a single test case with full RAG-to-LLM pipeline"""
        print(f"\n🧪 Running Test: {test_case.name}")
        print(f"📄 Description: {test_case.description}")
        print(f"📝 Document: '{test_case.document}'")
        print(f"❓ Query: '{test_case.query}'")
        
        test_start = time.perf_counter()
        
        # Step 1: Generate document embedding
        print("⏳ Generating document embedding...")
        doc_embedding, embedding_time = await self.measure_embedding_performance(test_case.document)
        print(f"✅ Document embedding generated in {embedding_time:.3f}s (dimension: {len(doc_embedding)})")
        
        # Step 2: Store document
        print("⏳ Storing document in vector database...")
        storage_time = await self.measure_storage_performance(vector_store, test_case.document, doc_embedding)
        print(f"✅ Document stored in {storage_time:.3f}s")
        
        # Step 3: Generate query embedding
        print("⏳ Generating query embedding...")
        query_embedding, query_embedding_time = await self.measure_embedding_performance(test_case.query)
        print(f"✅ Query embedding generated in {query_embedding_time:.3f}s")
        
        # Step 4: Retrieve similar documents
        print("⏳ Querying vector database...")
        retrieved_memories, retrieval_time = await self.measure_retrieval_performance(vector_store, query_embedding, top_k=3)
        print(f"✅ Retrieved {len(retrieved_memories)} memories in {retrieval_time:.3f}s")
        
        # Step 5: NEW - LLM Synthesis
        print("🧠 Synthesizing response with LLM...")
        context_chunks = [memory.content for memory in retrieved_memories] if retrieved_memories else []
        llm_response, synthesis_time = await self.measure_llm_synthesis_performance(test_case.query, context_chunks)
        print(f"✅ LLM response synthesized in {synthesis_time:.3f}s")
        
        test_end = time.perf_counter()
        total_time = test_end - test_start
        
        # Step 6: Validate results
        retrieval_validation = self.validate_retrieval_results(test_case, retrieved_memories)
        llm_validation = self.validate_llm_response(test_case, llm_response)
        
        # Collect similarity scores
        similarity_scores = []
        if retrieved_memories:
            for memory in retrieved_memories:
                score = getattr(memory, 'similarity_score', None)
                if score is not None:
                    similarity_scores.append(float(score))
        
        # Create performance metrics
        metrics = PerformanceMetrics(
            embedding_time=embedding_time + query_embedding_time,
            storage_time=storage_time,
            query_time=query_embedding_time,
            retrieval_time=retrieval_time,
            llm_synthesis_time=synthesis_time,  # NEW
            total_time=total_time,
            embedding_dimension=len(doc_embedding),
            top_k_results=len(retrieved_memories),
            similarity_scores=similarity_scores
        )
        
        # Print detailed results
        print(f"\n📊 Performance Metrics:")
        print(f"   • Total Time: {total_time:.3f}s")
        print(f"   • Embedding Time: {metrics.embedding_time:.3f}s")
        print(f"   • Storage Time: {storage_time:.3f}s")
        print(f"   • Retrieval Time: {retrieval_time:.3f}s")
        print(f"   • LLM Synthesis Time: {synthesis_time:.3f}s")  # NEW
        print(f"   • Embedding Dimension: {len(doc_embedding)}")
        print(f"   • Results Retrieved: {len(retrieved_memories)}")
        
        if similarity_scores:
            print(f"   • Similarity Scores: {[f'{score:.4f}' for score in similarity_scores]}")
        
        print(f"\n🔍 Retrieval Validation:")
        print(f"   • Test Passed: {'✅ YES' if retrieval_validation['passed'] else '❌ NO'}")
        print(f"   • Reason: {retrieval_validation['reason']}")
        print(f"   • Found Keywords: {retrieval_validation['found_keywords']}")
        
        if retrieval_validation['missing_keywords']:
            print(f"   • Missing Keywords: {retrieval_validation['missing_keywords']}")
        
        # NEW: LLM Response Validation
        print(f"\n🧠 LLM Response Validation:")
        print(f"   • LLM Test Passed: {'✅ YES' if llm_validation['passed'] else '❌ NO'}")
        print(f"   • Reason: {llm_validation['reason']}")
        print(f"   • Found LLM Keywords: {llm_validation['found_keywords']}")
        print(f"   • Response Length: {llm_validation['response_length']} characters")
        
        if llm_validation['missing_keywords']:
            print(f"   • Missing LLM Keywords: {llm_validation['missing_keywords']}")
        
        print(f"\n💬 Final LLM Response:")
        print(f"   '{llm_response}'")
        
        # Overall test passes if both retrieval and LLM validation pass
        overall_passed = retrieval_validation['passed'] and llm_validation['passed']
        
        return {
            "test_case": test_case.name,
            "passed": overall_passed,
            "retrieval_passed": retrieval_validation['passed'],
            "llm_passed": llm_validation['passed'],
            "metrics": asdict(metrics),
            "retrieval_validation": retrieval_validation,
            "llm_validation": llm_validation,
            "llm_response": llm_response
        }

    def print_summary(self):
        """Print comprehensive test summary including LLM results"""
        if not self.test_results:
            print("No test results to summarize.")
            return
        
        passed_tests = sum(1 for result in self.test_results if result['passed'])
        retrieval_passed = sum(1 for result in self.test_results if result['retrieval_passed'])
        llm_passed = sum(1 for result in self.test_results if result['llm_passed'])
        total_tests = len(self.test_results)
        
        print(f"\n" + "="*80)
        print(f"🎯 COMPREHENSIVE RAG + LLM TEST SUMMARY")
        print(f"="*80)
        print(f"📈 Overall Results: {passed_tests}/{total_tests} tests passed ({passed_tests/total_tests*100:.1f}%)")
        print(f"🔍 Retrieval Results: {retrieval_passed}/{total_tests} tests passed ({retrieval_passed/total_tests*100:.1f}%)")
        print(f"🧠 LLM Results: {llm_passed}/{total_tests} tests passed ({llm_passed/total_tests*100:.1f}%)")
        
        # Performance summary
        total_times = [result['metrics']['total_time'] for result in self.test_results]
        embedding_times = [result['metrics']['embedding_time'] for result in self.test_results]
        retrieval_times = [result['metrics']['retrieval_time'] for result in self.test_results]
        synthesis_times = [result['metrics']['llm_synthesis_time'] for result in self.test_results]  # NEW
        
        print(f"\n⚡ Performance Summary:")
        print(f"   • Average Total Time: {sum(total_times)/len(total_times):.3f}s")
        print(f"   • Average Embedding Time: {sum(embedding_times)/len(embedding_times):.3f}s")
        print(f"   • Average Retrieval Time: {sum(retrieval_times)/len(retrieval_times):.3f}s")
        print(f"   • Average LLM Synthesis Time: {sum(synthesis_times)/len(synthesis_times):.3f}s")  # NEW
        print(f"   • Fastest Test: {min(total_times):.3f}s")
        print(f"   • Slowest Test: {max(total_times):.3f}s")
        
        # Failed tests details
        failed_tests = [result for result in self.test_results if not result['passed']]
        if failed_tests:
            print(f"\n❌ Failed Tests ({len(failed_tests)}):")
            for result in failed_tests:
                retrieval_status = "✅" if result['retrieval_passed'] else "❌"
                llm_status = "✅" if result['llm_passed'] else "❌"
                print(f"   • {result['test_case']}: Retrieval {retrieval_status} | LLM {llm_status}")
        
        # Similarity score analysis
        all_scores = []
        for result in self.test_results:
            scores = result['metrics']['similarity_scores']
            if scores:
                all_scores.extend(scores)
        
        if all_scores:
            print(f"\n🎯 Similarity Score Analysis:")
            print(f"   • Average Similarity: {sum(all_scores)/len(all_scores):.4f}")
            print(f"   • Highest Similarity: {max(all_scores):.4f}")
            print(f"   • Lowest Similarity: {min(all_scores):.4f}")
        
        # NEW: LLM Response Analysis
        response_lengths = [result['llm_validation']['response_length'] for result in self.test_results]
        print(f"\n💬 LLM Response Analysis:")
        print(f"   • Average Response Length: {sum(response_lengths)/len(response_lengths):.1f} characters")
        print(f"   • Shortest Response: {min(response_lengths)} characters")
        print(f"   • Longest Response: {max(response_lengths)} characters")

async def main():
    print("🚀 Starting Enhanced Full RAG + LLM Integration Test Suite\n")
    print("This comprehensive test will evaluate:")
    print("• Embedding generation speed and accuracy")
    print("• Vector storage performance")
    print("• Retrieval speed and relevance")
    print("• LLM synthesis quality and speed")  # NEW
    print("• End-to-end RAG-to-LLM pipeline performance")
    print("• Multiple test scenarios and edge cases")

    # The specific, existing user ID you want to use for the test
    TEST_USER_ID = uuid.UUID("f0fe7c3b-5618-424b-ba75-23f1af5fdee9")

    # Initialize tester
    try:
        tester = RAGTester(TEST_USER_ID)
    except ValueError as e:
        print(f"ERROR: {e}")
        return
    
    # Create a database session for this test
    async with AsyncSessionFactory() as session:
        vector_store = VectorStoreService(session)

        # --- SETUP: Ensure the user exists before proceeding ---
        print(f"\n--- Ensuring user {TEST_USER_ID} exists ---")
        user = await session.get(User, TEST_USER_ID)
        if not user:
            print(f"User not found, creating new user...")
            new_user = User(
                uuid=TEST_USER_ID,
                username="integration_test_user",
                email="test@example.com",
                password_hash="a_fake_password_hash"
            )
            session.add(new_user)
            await session.commit()
            print("✅ User created successfully.")
        else:
            print("✅ User already exists.")

        # --- ORIGINAL TEST WITH LLM INTEGRATION ---
        print("\n" + "="*60)
        print("🔄 RUNNING ORIGINAL TEST WITH LLM SYNTHESIS")
        print("="*60)
        
        print("\n--- Step 1: Generating embedding and seeding the database ---")
        doc_text = "The final project deadline is August 30, 2025, and submissions must be made before 5 PM."
        print(f"🔹 Document to Store: '{doc_text}'")
                
        doc_embedding = await tester.ml_service.generate_embedding(doc_text)
        assert isinstance(doc_embedding, list) and len(doc_embedding) == 768

        await vector_store.add_memory(
            user_id=TEST_USER_ID,
            content=doc_text,
            embedding=doc_embedding
        )
        print("✅ Sample memory has been embedded and stored.")

        print("\n--- Step 2: Testing the retrieval loop ---")
        user_query = "When is the final submission due?"
        print(f"🔹 User Query: '{user_query}'")

        query_embedding = await tester.ml_service.generate_embedding(user_query)

        print("⏳ Querying vector database for similar memories...")
        retrieved_memories = await vector_store.query_memories(
            user_id=TEST_USER_ID,
            query_embedding=query_embedding,
            top_k=1
        )

        print(f"✅ Found {len(retrieved_memories)} relevant memory/memories.")
        assert len(retrieved_memories) > 0

        # NEW: LLM Integration Step
        print("\n--- Step 3: Synthesizing response with LLM ---")
        context_chunks = [memory.content for memory in retrieved_memories]
        print(f"📄 Context passed to LLM: {context_chunks}")
        
        final_response = await tester.ml_service.synthesize_response_from_context(user_query, context_chunks)
        
        # Extract text from LLMResult object if needed
        final_response_text = final_response.text if hasattr(final_response, 'text') else str(final_response)
        
        print("\n✅ --- FINAL LLM RESPONSE ---")
        print(f"'{final_response_text}'")
        print("----------------------------")
        
        # Validate LLM response contains expected information
        assert "August 30" in final_response_text
        assert "5 PM" in final_response_text or "5:00" in final_response_text
        
        print("✅ Original RAG + LLM Integration Test Passed Successfully!")
        
        # --- ENHANCED TEST SUITE ---
        print("\n" + "="*60)
        print("🚀 RUNNING ENHANCED TEST SUITE WITH LLM")
        print("="*60)
        
        test_cases = tester.create_test_cases()
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n{'='*20} TEST {i}/{len(test_cases)} {'='*20}")
            result = await tester.run_single_test(test_case, vector_store)
            tester.test_results.append(result)
            
            # Small delay between tests to avoid overwhelming the system
            await asyncio.sleep(0.5)  # Increased delay for LLM calls
        
        # Print comprehensive summary
        tester.print_summary()
        
        print(f"\n🎉 All RAG + LLM tests completed! Check the detailed results above.")

if __name__ == "__main__":
    if not os.getenv("GEMINI_API_KEY"):
        print("ERROR: Please set the GEMINI_API_KEY environment variable.")
    else:
        asyncio.run(main())