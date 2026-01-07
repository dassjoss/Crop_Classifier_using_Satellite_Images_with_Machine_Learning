"""
Memory management utilities for efficient data processing.
"""

import psutil
import gc
import time
from typing import Optional


class MemoryManager:
    """
    Monitors and manages memory usage during data processing.
    """
    
    def __init__(self, memory_limit: float = 70.0, check_interval: float = 1.0):
        """
        Initialize memory manager.
        
        Args:
            memory_limit: Maximum memory usage percentage (0-100)
            check_interval: Seconds to wait between memory checks
        """
        self.memory_limit = memory_limit
        self.check_interval = check_interval
    
    def get_memory_usage(self) -> float:
        """
        Get current memory usage percentage.
        
        Returns:
            Memory usage as percentage (0-100)
        """
        return psutil.virtual_memory().percent
    
    def get_memory_info(self) -> dict:
        """
        Get detailed memory information.
        
        Returns:
            Dictionary with memory statistics
        """
        mem = psutil.virtual_memory()
        return {
            'total_gb': mem.total / (1024**3),
            'available_gb': mem.available / (1024**3),
            'used_gb': mem.used / (1024**3),
            'percent': mem.percent
        }
    
    def check_memory(self, verbose: bool = True) -> bool:
        """
        Check if memory usage is within limits.
        
        Args:
            verbose: Whether to print warnings
            
        Returns:
            True if within limits, False otherwise
        """
        usage = self.get_memory_usage()
        
        if usage > self.memory_limit:
            if verbose:
                print(f"⚠️  Memory usage high: {usage:.1f}% > {self.memory_limit}%")
            return False
        
        return True
    
    def wait_for_memory(self, timeout: Optional[float] = None, verbose: bool = True) -> bool:
        """
        Wait until memory usage drops below limit.
        
        Args:
            timeout: Maximum seconds to wait (None for no timeout)
            verbose: Whether to print status
            
        Returns:
            True if memory dropped below limit, False if timeout
        """
        start_time = time.time()
        
        while not self.check_memory(verbose=False):
            if verbose:
                usage = self.get_memory_usage()
                print(f"⏳ Waiting for memory to drop... Current: {usage:.1f}%")
            
            # Force garbage collection
            gc.collect()
            time.sleep(self.check_interval)
            
            # Check timeout
            if timeout and (time.time() - start_time) > timeout:
                if verbose:
                    print(f"⚠️  Timeout reached after {timeout}s")
                return False
        
        if verbose:
            print(f"✅ Memory usage acceptable: {self.get_memory_usage():.1f}%")
        
        return True
    
    def cleanup(self, verbose: bool = True):
        """
        Force garbage collection to free memory.
        
        Args:
            verbose: Whether to print before/after usage
        """
        if verbose:
            before = self.get_memory_usage()
            print(f"🧹 Cleaning memory... (current: {before:.1f}%)")
        
        gc.collect()
        time.sleep(0.5)  # Give system time to free memory
        
        if verbose:
            after = self.get_memory_usage()
            freed = before - after
            print(f"✅ Memory cleaned: {after:.1f}% (freed {freed:.1f}%)")
    
    def memory_safe_operation(self, operation_func, *args, 
                             max_retries: int = 3, **kwargs):
        """
        Execute an operation with memory management.
        Waits for memory and retries if needed.
        
        Args:
            operation_func: Function to execute
            *args: Positional arguments for function
            max_retries: Maximum number of retry attempts
            **kwargs: Keyword arguments for function
            
        Returns:
            Result of operation_func
        """
        for attempt in range(max_retries):
            # Wait for memory to be available
            if not self.wait_for_memory(timeout=30):
                print(f"⚠️  Attempt {attempt + 1}/{max_retries}: Memory still high, trying anyway...")
            
            try:
                result = operation_func(*args, **kwargs)
                return result
            except MemoryError as e:
                print(f"❌ MemoryError on attempt {attempt + 1}/{max_retries}")
                self.cleanup(verbose=True)
                
                if attempt == max_retries - 1:
                    raise e
                
                time.sleep(2)
        
        raise RuntimeError("Operation failed after all retries")
    
    def print_memory_status(self):
        """Print detailed memory status."""
        info = self.get_memory_info()
        
        print("\n💾 MEMORY STATUS")
        print("="*50)
        print(f"Total:     {info['total_gb']:.2f} GB")
        print(f"Available: {info['available_gb']:.2f} GB")
        print(f"Used:      {info['used_gb']:.2f} GB")
        print(f"Usage:     {info['percent']:.1f}%")
        
        if info['percent'] > self.memory_limit:
            print(f"⚠️  Above limit ({self.memory_limit}%)")
        else:
            print(f"✅ Within limit ({self.memory_limit}%)")
        print("="*50)
