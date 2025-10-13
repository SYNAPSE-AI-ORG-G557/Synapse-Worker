import time
import asyncio
from typing import Dict, Any, Optional
import structlog
from dataclasses import dataclass, field
from collections import defaultdict, deque

log = structlog.get_logger(__name__)

@dataclass
class PerformanceMetrics:
    """Performance metrics for memory operations."""
    operation_count: int = 0
    total_time: float = 0.0
    min_time: float = float('inf')
    max_time: float = 0.0
    recent_times: deque = field(default_factory=lambda: deque(maxlen=100))
    
    @property
    def avg_time(self) -> float:
        return self.total_time / self.operation_count if self.operation_count > 0 else 0.0
    
    @property
    def recent_avg_time(self) -> float:
        return sum(self.recent_times) / len(self.recent_times) if self.recent_times else 0.0

class PerformanceMonitor:
    """
    Monitor and track performance metrics for memory system operations.
    """
    
    def __init__(self):
        self.metrics: Dict[str, PerformanceMetrics] = defaultdict(PerformanceMetrics)
        self.start_times: Dict[str, float] = {}
        
    def start_timer(self, operation: str) -> str:
        """Start timing an operation and return a timer ID."""
        timer_id = f"{operation}_{int(time.time() * 1000000)}"
        self.start_times[timer_id] = time.time()
        return timer_id
    
    def end_timer(self, timer_id: str) -> float:
        """End timing an operation and return the duration."""
        if timer_id not in self.start_times:
            log.warning("Timer not found", timer_id=timer_id)
            return 0.0
            
        duration = time.time() - self.start_times[timer_id]
        del self.start_times[timer_id]
        
        # Extract operation name from timer_id
        operation = timer_id.rsplit('_', 1)[0]
        
        # Update metrics
        metrics = self.metrics[operation]
        metrics.operation_count += 1
        metrics.total_time += duration
        metrics.min_time = min(metrics.min_time, duration)
        metrics.max_time = max(metrics.max_time, duration)
        metrics.recent_times.append(duration)
        
        return duration
    
    async def time_async_operation(self, operation: str, coro):
        """Time an async operation."""
        timer_id = self.start_timer(operation)
        try:
            result = await coro
            duration = self.end_timer(timer_id)
            log.debug("Async operation completed", operation=operation, duration=duration)
            return result
        except Exception as e:
            self.end_timer(timer_id)
            log.error("Async operation failed", operation=operation, error=str(e))
            raise
    
    def time_sync_operation(self, operation: str, func, *args, **kwargs):
        """Time a sync operation."""
        timer_id = self.start_timer(operation)
        try:
            result = func(*args, **kwargs)
            duration = self.end_timer(timer_id)
            log.debug("Sync operation completed", operation=operation, duration=duration)
            return result
        except Exception as e:
            self.end_timer(timer_id)
            log.error("Sync operation failed", operation=operation, error=str(e))
            raise
    
    def get_metrics(self, operation: Optional[str] = None) -> Dict[str, Any]:
        """Get performance metrics for an operation or all operations."""
        if operation:
            if operation not in self.metrics:
                return {}
            metrics = self.metrics[operation]
            return {
                "operation": operation,
                "count": metrics.operation_count,
                "total_time": round(metrics.total_time, 4),
                "avg_time": round(metrics.avg_time, 4),
                "min_time": round(metrics.min_time, 4) if metrics.min_time != float('inf') else 0,
                "max_time": round(metrics.max_time, 4),
                "recent_avg_time": round(metrics.recent_avg_time, 4),
                "recent_count": len(metrics.recent_times)
            }
        else:
            return {
                op: {
                    "operation": op,
                    "count": metrics.operation_count,
                    "total_time": round(metrics.total_time, 4),
                    "avg_time": round(metrics.avg_time, 4),
                    "min_time": round(metrics.min_time, 4) if metrics.min_time != float('inf') else 0,
                    "max_time": round(metrics.max_time, 4),
                    "recent_avg_time": round(metrics.recent_avg_time, 4),
                    "recent_count": len(metrics.recent_times)
                }
                for op, metrics in self.metrics.items()
            }
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of all performance metrics."""
        total_operations = sum(m.operation_count for m in self.metrics.values())
        total_time = sum(m.total_time for m in self.metrics.values())
        
        return {
            "total_operations": total_operations,
            "total_time": round(total_time, 4),
            "avg_time_per_operation": round(total_time / total_operations, 4) if total_operations > 0 else 0,
            "operations": list(self.metrics.keys()),
            "active_timers": len(self.start_times)
        }
    
    def reset_metrics(self, operation: Optional[str] = None):
        """Reset metrics for an operation or all operations."""
        if operation:
            if operation in self.metrics:
                del self.metrics[operation]
                log.info("Reset metrics for operation", operation=operation)
        else:
            self.metrics.clear()
            self.start_times.clear()
            log.info("Reset all performance metrics")

# Global performance monitor instance
performance_monitor = PerformanceMonitor()
