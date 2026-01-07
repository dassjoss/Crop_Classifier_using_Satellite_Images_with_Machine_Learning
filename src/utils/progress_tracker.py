"""
Progress tracking with pause/resume functionality.
Based on juanca_pausable.py progress tracking system.
"""

import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Dict, Any, Callable
from datetime import datetime


class ProgressTracker:
    """
    Tracks processing progress with pause/resume capability.
    Saves progress to JSON file for resumption after interruption.
    """
    
    def __init__(self, progress_file: str = 'progress.json', 
                 enable_controls: bool = True):
        """
        Initialize progress tracker.
        
        Args:
            progress_file: Path to JSON file for saving progress
            enable_controls: Whether to enable keyboard controls
        """
        self.progress_file = Path(progress_file)
        self.enable_controls = enable_controls
        
        # State
        self.paused = False
        self.should_continue = True
        self.input_thread = None
        
        # Progress data
        self.progress = self.load_progress()
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._handle_ctrl_c)
        
        if enable_controls:
            self._print_controls()
            self._start_input_thread()
    
    def _print_controls(self):
        """Print available keyboard controls."""
        print("\n⏯️  PROGRESS TRACKER - KEYBOARD CONTROLS")
        print("="*60)
        print("   'p' + Enter = PAUSE processing")
        print("   'r' + Enter = RESUME processing")
        print("   'q' + Enter = QUIT with save")
        print("   Ctrl+C      = Emergency pause and save")
        print("="*60)
    
    def _handle_ctrl_c(self, signum, frame):
        """Handle Ctrl+C gracefully."""
        print("\n\n🛑 CTRL+C DETECTED")
        print("⏸️  Pausing and saving progress...")
        self.paused = True
        self.save_progress()
        print("💾 Progress saved")
        print("🔄 Run again to continue from where you left off")
        sys.exit(0)
    
    def _start_input_thread(self):
        """Start background thread for keyboard input."""
        def input_loop():
            while self.should_continue:
                try:
                    cmd = input().strip().lower()
                    if cmd == 'p':
                        self.pause()
                    elif cmd == 'r':
                        self.resume()
                    elif cmd == 'q':
                        self.quit()
                except (EOFError, KeyboardInterrupt):
                    break
        
        self.input_thread = threading.Thread(target=input_loop, daemon=True)
        self.input_thread.start()
    
    def pause(self):
        """Pause processing."""
        self.paused = True
        print("⏸️  PAUSED - Press 'r' + Enter to resume")
    
    def resume(self):
        """Resume processing."""
        self.paused = False
        print("▶️  RESUMED")
    
    def quit(self):
        """Quit with save."""
        print("🛑 QUITTING - Saving progress...")
        self.save_progress()
        self.should_continue = False
        print("💾 Progress saved. Goodbye!")
        sys.exit(0)
    
    def wait_if_paused(self) -> bool:
        """
        Wait while paused.
        
        Returns:
            True if should continue, False if should stop
        """
        while self.paused and self.should_continue:
            time.sleep(0.5)
        return self.should_continue
    
    def load_progress(self) -> Dict[str, Any]:
        """
        Load progress from file.
        
        Returns:
            Dictionary with progress data
        """
        if self.progress_file.exists():
            try:
                with open(self.progress_file, 'r') as f:
                    progress = json.load(f)
                print(f"📂 Loaded previous progress from: {self.progress_file}")
                self._print_progress_summary(progress)
                return progress
            except Exception as e:
                print(f"⚠️  Error loading progress: {e}")
        
        # Return default progress structure
        return {
            'started_at': datetime.now().isoformat(),
            'last_updated': None,
            'current_file': None,
            'current_chunk': 0,
            'completed_files': [],
            'total_samples': 0,
            'custom_data': {}
        }
    
    def save_progress(self):
        """Save current progress to file."""
        try:
            self.progress['last_updated'] = datetime.now().isoformat()
            
            with open(self.progress_file, 'w') as f:
                json.dump(self.progress, f, indent=2)
            
            print(f"💾 Progress saved to: {self.progress_file}")
        except Exception as e:
            print(f"❌ Error saving progress: {e}")
    
    def update(self, **kwargs):
        """
        Update progress data.
        
        Args:
            **kwargs: Key-value pairs to update in progress
        """
        self.progress.update(kwargs)
    
    def update_custom(self, key: str, value: Any):
        """
        Update custom data in progress.
        
        Args:
            key: Custom data key
            value: Custom data value
        """
        if 'custom_data' not in self.progress:
            self.progress['custom_data'] = {}
        self.progress['custom_data'][key] = value
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get progress value.
        
        Args:
            key: Progress key
            default: Default value if key not found
            
        Returns:
            Progress value or default
        """
        return self.progress.get(key, default)
    
    def get_custom(self, key: str, default: Any = None) -> Any:
        """
        Get custom data value.
        
        Args:
            key: Custom data key
            default: Default value if key not found
            
        Returns:
            Custom data value or default
        """
        return self.progress.get('custom_data', {}).get(key, default)
    
    def mark_file_complete(self, filename: str):
        """
        Mark a file as completed.
        
        Args:
            filename: Name of completed file
        """
        if 'completed_files' not in self.progress:
            self.progress['completed_files'] = []
        
        if filename not in self.progress['completed_files']:
            self.progress['completed_files'].append(filename)
            print(f"✅ Marked complete: {filename}")
            self.save_progress()
    
    def is_file_complete(self, filename: str) -> bool:
        """
        Check if a file is already completed.
        
        Args:
            filename: Name of file to check
            
        Returns:
            True if file is completed
        """
        return filename in self.progress.get('completed_files', [])
    
    def reset(self):
        """Reset all progress."""
        self.progress = {
            'started_at': datetime.now().isoformat(),
            'last_updated': None,
            'current_file': None,
            'current_chunk': 0,
            'completed_files': [],
            'total_samples': 0,
            'custom_data': {}
        }
        self.save_progress()
        print("🔄 Progress reset")
    
    def _print_progress_summary(self, progress: Dict[str, Any]):
        """Print summary of loaded progress."""
        print("\n📊 PROGRESS SUMMARY")
        print("="*60)
        print(f"Started:         {progress.get('started_at', 'Unknown')}")
        print(f"Last updated:    {progress.get('last_updated', 'Never')}")
        print(f"Current file:    {progress.get('current_file', 'None')}")
        print(f"Current chunk:   {progress.get('current_chunk', 0)}")
        print(f"Completed files: {len(progress.get('completed_files', []))}")
        print(f"Total samples:   {progress.get('total_samples', 0):,}")
        print("="*60)
    
    def print_status(self):
        """Print current progress status."""
        self._print_progress_summary(self.progress)
