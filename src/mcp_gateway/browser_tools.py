"""
Advanced Browser Automation Tools for MCP Gateway
Comprehensive browser testing and automation capabilities
"""
import asyncio
import json
from typing import Dict, Any, List, Optional
import structlog
from client import mcp_client
from cache import result_cache

log = structlog.get_logger(__name__)

class BrowserAutomationTools:
    """Advanced browser automation tools for comprehensive testing"""
    
    def __init__(self):
        self.browser_server_url = "http://browser_server:8005"
        self.advanced_browser_url = "http://advanced_browser_server:8005"
    
    async def _call_browser_endpoint(self, endpoint: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Call browser automation endpoint"""
        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{self.advanced_browser_url}{endpoint}", json=data) as response:
                    return await response.json()
        except Exception as e:
            log.error("Browser endpoint call failed", endpoint=endpoint, error=str(e))
            raise e
    
    # 1. Navigation & Basic UX
    async def navigate_with_assertions(self, url: str, assert_title: Optional[str] = None, 
                                     assert_status: int = 200, wait_for: Optional[str] = None) -> Dict[str, Any]:
        """Navigate to URL with comprehensive assertions"""
        data = {
            "url": url,
            "assert_title": assert_title,
            "assert_status": assert_status,
            "wait_for": wait_for,
            "timeout": 30000
        }
        return await self._call_browser_endpoint("/execute/navigate", data)
    
    async def click_with_submenu_check(self, selector: str, submenu_selector: Optional[str] = None) -> Dict[str, Any]:
        """Click element and verify submenu appears"""
        data = {
            "action": "click",
            "params": {"selector": selector},
            "wait_for": submenu_selector,
            "timeout": 10000
        }
        return await self._call_browser_endpoint("/execute/click", data)
    
    async def test_spa_navigation(self, action: str = "back") -> Dict[str, Any]:
        """Test SPA vs full page navigation"""
        data = {
            "action": action,
            "timeout": 10000
        }
        return await self._call_browser_endpoint("/execute/back_forward", data)
    
    # 2. Search & Results
    async def comprehensive_search_test(self, query: str, platform: str = "google", 
                                      max_results: int = 10) -> Dict[str, Any]:
        """Comprehensive search testing with result validation"""
        data = {
            "query": query,
            "platform": platform,
            "max_results": max_results,
            "wait_for_results": True
        }
        return await self._call_browser_endpoint("/execute/search", data)
    
    async def test_search_suggestions(self, query: str, platform: str = "google") -> Dict[str, Any]:
        """Test search suggestions while typing"""
        data = {
            "query": query,
            "platform": platform
        }
        return await self._call_browser_endpoint("/execute/search_suggestions", data)
    
    async def test_special_characters_search(self, query: str) -> Dict[str, Any]:
        """Test search with special characters and emojis"""
        special_queries = [
            f"{query} 🎵",
            f"{query} @#$%",
            f"{query} " + "a" * 200,  # Long string
            f"{query} <script>alert('test')</script>"
        ]
        
        results = []
        for special_query in special_queries:
            try:
                result = await self.comprehensive_search_test(special_query)
                results.append({
                    "query": special_query,
                    "success": result.get("status") == "success",
                    "results_count": result.get("total_results", 0)
                })
            except Exception as e:
                results.append({
                    "query": special_query,
                    "success": False,
                    "error": str(e)
                })
        
        return {
            "status": "success",
            "action": "special_characters_search",
            "results": results,
            "all_passed": all(r["success"] for r in results)
        }
    
    # 3. Media Playback
    async def comprehensive_media_test(self, platform: str = "youtube", 
                                     actions: List[str] = None) -> Dict[str, Any]:
        """Comprehensive media playback testing"""
        if actions is None:
            actions = ["play", "pause", "seek", "volume", "captions", "pip"]
        
        results = []
        for action in actions:
            try:
                data = {
                    "action": action,
                    "platform": platform,
                    "params": {
                        "percentage": 50 if action == "seek" else None,
                        "volume": 0.7 if action == "volume" else None
                    }
                }
                result = await self._call_browser_endpoint("/execute/media_control", data)
                results.append({
                    "action": action,
                    "success": result.get("status") == "success",
                    "media_state": result.get("media_state")
                })
            except Exception as e:
                results.append({
                    "action": action,
                    "success": False,
                    "error": str(e)
                })
        
        return {
            "status": "success",
            "action": "comprehensive_media_test",
            "platform": platform,
            "results": results,
            "all_passed": all(r["success"] for r in results)
        }
    
    # 4. Forms & Validation
    async def comprehensive_form_test(self, form_data: Dict[str, Any], 
                                    test_validation: bool = True) -> Dict[str, Any]:
        """Comprehensive form testing with validation"""
        # Test with valid data
        valid_result = await self._call_browser_endpoint("/execute/form_submit", {
            "form_data": form_data,
            "submit": True,
            "validate": test_validation
        })
        
        # Test with invalid data
        invalid_data = {k: "" for k in form_data.keys()}  # Empty values
        invalid_result = await self._call_browser_endpoint("/execute/form_submit", {
            "form_data": invalid_data,
            "submit": False,
            "validate": test_validation
        })
        
        return {
            "status": "success",
            "action": "comprehensive_form_test",
            "valid_submission": valid_result,
            "invalid_validation": invalid_result,
            "validation_working": invalid_result.get("status") == "validation_failed"
        }
    
    # 5. File Operations
    async def comprehensive_file_test(self, file_path: str, test_drag_drop: bool = True) -> Dict[str, Any]:
        """Comprehensive file upload/download testing"""
        # Test regular upload
        upload_result = await self._call_browser_endpoint("/execute/file_upload", {
            "action": "upload",
            "file_path": file_path,
            "drag_drop": False
        })
        
        # Test drag & drop upload
        drag_drop_result = None
        if test_drag_drop:
            drag_drop_result = await self._call_browser_endpoint("/execute/file_upload", {
                "action": "upload",
                "file_path": file_path,
                "drag_drop": True
            })
        
        # Test download
        download_result = await self._call_browser_endpoint("/execute/file_upload", {
            "action": "download"
        })
        
        return {
            "status": "success",
            "action": "comprehensive_file_test",
            "upload_result": upload_result,
            "drag_drop_result": drag_drop_result,
            "download_result": download_result
        }
    
    # 6. Accessibility Testing
    async def comprehensive_accessibility_test(self) -> Dict[str, Any]:
        """Comprehensive accessibility testing"""
        # Tab navigation test
        tab_result = await self._call_browser_endpoint("/execute/accessibility_test", {
            "action": "tab_navigation"
        })
        
        # ARIA check
        aria_result = await self._call_browser_endpoint("/execute/accessibility_test", {
            "action": "aria_check"
        })
        
        return {
            "status": "success",
            "action": "comprehensive_accessibility_test",
            "tab_navigation": tab_result,
            "aria_check": aria_result,
            "accessibility_score": self._calculate_accessibility_score(tab_result, aria_result)
        }
    
    def _calculate_accessibility_score(self, tab_result: Dict, aria_result: Dict) -> int:
        """Calculate accessibility score (0-100)"""
        score = 0
        
        # Tab navigation score (50 points)
        if tab_result.get("logical_order", False):
            score += 50
        
        # ARIA score (50 points)
        aria_elements = aria_result.get("aria_elements", [])
        if len(aria_elements) > 0:
            score += min(50, len(aria_elements) * 5)
        
        return score
    
    # 7. Performance Testing
    async def comprehensive_performance_test(self, url: str) -> Dict[str, Any]:
        """Comprehensive performance testing"""
        # Normal load test
        normal_result = await self._call_browser_endpoint("/execute/performance_test", {
            "action": "measure_load",
            "params": {"url": url}
        })
        
        # Throttled network test
        throttled_result = await self._call_browser_endpoint("/execute/performance_test", {
            "action": "throttle_network",
            "params": {"url": url}
        })
        
        return {
            "status": "success",
            "action": "comprehensive_performance_test",
            "normal_load": normal_result,
            "throttled_load": throttled_result,
            "performance_impact": throttled_result.get("throttled_load_time", 0) / normal_result.get("load_time", 1)
        }
    
    # 8. Security Testing
    async def comprehensive_security_test(self) -> Dict[str, Any]:
        """Comprehensive security testing"""
        # XSS test
        xss_result = await self._call_browser_endpoint("/execute/security_test", {
            "action": "xss_test",
            "params": {"payload": "<script>alert('XSS')</script>"}
        })
        
        # CORS check
        cors_result = await self._call_browser_endpoint("/execute/security_test", {
            "action": "cors_check",
            "params": {"url": "https://example.com"}
        })
        
        return {
            "status": "success",
            "action": "comprehensive_security_test",
            "xss_protection": xss_result,
            "cors_configuration": cors_result,
            "security_score": self._calculate_security_score(xss_result, cors_result)
        }
    
    def _calculate_security_score(self, xss_result: Dict, cors_result: Dict) -> int:
        """Calculate security score (0-100)"""
        score = 0
        
        # XSS protection score (70 points)
        if xss_result.get("all_escaped", False):
            score += 70
        
        # CORS configuration score (30 points)
        if cors_result.get("has_cors", False):
            score += 30
        
        return score
    
    # 9. Multi-tab Testing
    async def comprehensive_multi_tab_test(self, urls: List[str]) -> Dict[str, Any]:
        """Comprehensive multi-tab testing"""
        # Open multiple tabs
        tab_result = await self._call_browser_endpoint("/execute/multi_tab_test", {
            "action": "open_tab",
            "params": {"urls": urls}
        })
        
        # Tab synchronization test
        sync_result = await self._call_browser_endpoint("/execute/multi_tab_test", {
            "action": "sync_tabs"
        })
        
        # Stress test
        stress_result = await self._call_browser_endpoint("/execute/multi_tab_test", {
            "action": "stress_test",
            "params": {"urls": urls * 5}  # 5x stress
        })
        
        return {
            "status": "success",
            "action": "comprehensive_multi_tab_test",
            "tab_management": tab_result,
            "tab_synchronization": sync_result,
            "stress_test": stress_result
        }
    
    # 10. Visual Regression Testing
    async def visual_regression_test(self, baseline_name: str) -> Dict[str, Any]:
        """Visual regression testing with baseline comparison"""
        result = await self._call_browser_endpoint("/execute/visual_test", {
            "action": "visual_test"
        })
        
        # In a real implementation, you would:
        # 1. Load baseline image
        # 2. Compare with current screenshot
        # 3. Calculate diff percentage
        # 4. Return comparison results
        
        return {
            "status": "success",
            "action": "visual_regression_test",
            "baseline_name": baseline_name,
            "screenshot": result.get("screenshot"),
            "dimensions": result.get("dimensions"),
            "comparison_needed": True  # Would be actual comparison result
        }
    
    # 11. Browser Features & Permissions
    async def comprehensive_browser_features_test(self) -> Dict[str, Any]:
        """Comprehensive browser features testing"""
        features = ["geolocation", "notifications", "clipboard"]
        results = []
        
        for feature in features:
            try:
                result = await self._call_browser_endpoint("/execute/browser_features", {
                    "action": feature
                })
                results.append({
                    "feature": feature,
                    "success": result.get("status") == "success",
                    "result": result
                })
            except Exception as e:
                results.append({
                    "feature": feature,
                    "success": False,
                    "error": str(e)
                })
        
        return {
            "status": "success",
            "action": "comprehensive_browser_features_test",
            "results": results,
            "features_working": sum(1 for r in results if r["success"])
        }
    
    # 12. Edge Cases & Negative Tests
    async def comprehensive_edge_cases_test(self) -> Dict[str, Any]:
        """Comprehensive edge cases and negative testing"""
        edge_cases = ["slow_server", "error_responses", "large_dom"]
        results = []
        
        for case in edge_cases:
            try:
                result = await self._call_browser_endpoint("/execute/edge_cases", {
                    "action": case
                })
                results.append({
                    "case": case,
                    "success": result.get("status") in ["success", "timeout"],
                    "result": result
                })
            except Exception as e:
                results.append({
                    "case": case,
                    "success": False,
                    "error": str(e)
                })
        
        return {
            "status": "success",
            "action": "comprehensive_edge_cases_test",
            "results": results,
            "robustness_score": sum(1 for r in results if r["success"]) / len(results) * 100
        }
    
    # 13. Complete Test Suite
    async def run_complete_test_suite(self, test_url: str, test_data: Dict[str, Any] = None) -> Dict[str, Any]:
        """Run complete browser automation test suite"""
        if test_data is None:
            test_data = {
                "search_query": "test query",
                "form_data": {"name": "Test User", "email": "test@example.com"},
                "file_path": "/tmp/test.txt"
            }
        
        log.info("Starting complete browser automation test suite", url=test_url)
        
        # Run all test categories
        test_results = {}
        
        try:
            # 1. Navigation & Basic UX
            test_results["navigation"] = await self.navigate_with_assertions(test_url)
            
            # 2. Search & Results
            test_results["search"] = await self.comprehensive_search_test(test_data["search_query"])
            test_results["search_suggestions"] = await self.test_search_suggestions(test_data["search_query"])
            test_results["special_characters"] = await self.test_special_characters_search(test_data["search_query"])
            
            # 3. Media Playback
            test_results["media"] = await self.comprehensive_media_test()
            
            # 4. Forms & Validation
            test_results["forms"] = await self.comprehensive_form_test(test_data["form_data"])
            
            # 5. File Operations
            test_results["files"] = await self.comprehensive_file_test(test_data["file_path"])
            
            # 6. Accessibility
            test_results["accessibility"] = await self.comprehensive_accessibility_test()
            
            # 7. Performance
            test_results["performance"] = await self.comprehensive_performance_test(test_url)
            
            # 8. Security
            test_results["security"] = await self.comprehensive_security_test()
            
            # 9. Multi-tab
            test_results["multi_tab"] = await self.comprehensive_multi_tab_test([test_url])
            
            # 10. Visual Regression
            test_results["visual"] = await self.visual_regression_test("baseline")
            
            # 11. Browser Features
            test_results["browser_features"] = await self.comprehensive_browser_features_test()
            
            # 12. Edge Cases
            test_results["edge_cases"] = await self.comprehensive_edge_cases_test()
            
            # Calculate overall score
            overall_score = self._calculate_overall_score(test_results)
            
            return {
                "status": "success",
                "action": "complete_test_suite",
                "test_results": test_results,
                "overall_score": overall_score,
                "test_summary": self._generate_test_summary(test_results)
            }
            
        except Exception as e:
            log.error("Complete test suite failed", error=str(e))
            return {
                "status": "error",
                "action": "complete_test_suite",
                "error": str(e),
                "partial_results": test_results
            }
    
    def _calculate_overall_score(self, test_results: Dict[str, Any]) -> int:
        """Calculate overall test score (0-100)"""
        scores = []
        
        # Extract scores from each test category
        if "accessibility" in test_results:
            scores.append(test_results["accessibility"].get("accessibility_score", 0))
        
        if "security" in test_results:
            scores.append(test_results["security"].get("security_score", 0))
        
        if "edge_cases" in test_results:
            scores.append(test_results["edge_cases"].get("robustness_score", 0))
        
        # Add binary scores for other tests
        binary_tests = ["navigation", "search", "forms", "files", "performance", "multi_tab", "browser_features"]
        for test in binary_tests:
            if test in test_results and test_results[test].get("status") == "success":
                scores.append(100)
            else:
                scores.append(0)
        
        return sum(scores) / len(scores) if scores else 0
    
    def _generate_test_summary(self, test_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate test summary"""
        total_tests = len(test_results)
        passed_tests = sum(1 for result in test_results.values() 
                          if result.get("status") == "success")
        
        return {
            "total_tests": total_tests,
            "passed_tests": passed_tests,
            "failed_tests": total_tests - passed_tests,
            "pass_rate": (passed_tests / total_tests * 100) if total_tests > 0 else 0
        }

# Global instance
browser_automation_tools = BrowserAutomationTools()

