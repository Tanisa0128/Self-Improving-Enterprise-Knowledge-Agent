"""In-memory conversational checkpoints and idle-session cleanup."""
import uuid
import time
import threading
from langgraph.checkpoint.memory import InMemorySaver

from config import RETENTION_PERIOD, CLEANUP_INTERVAL

memory = InMemorySaver()
session_activity = {}
session_lock = threading.Lock()

def create_session():
    thread_id = uuid.uuid4().hex

    with session_lock:
        session_activity[thread_id] = {
            "last_activity": time.monotonic(),
            "is_running": False
        }

    return {
        "configurable": {
            "thread_id": thread_id
        }
    }

def start_execution(config):
    thread_id = config["configurable"]["thread_id"]

    with session_lock:
        session = session_activity.get(thread_id)

        if session is None:
            return "expired"

        if session["is_running"]:
            return "busy"

        if time.monotonic() - session["last_activity"] >= RETENTION_PERIOD:
            return "expired"

        session["is_running"] = True
        session["last_activity"] = time.monotonic()

        return "active"

def end_execution(config):
    thread_id = config["configurable"]["thread_id"]

    with session_lock:
        session = session_activity.get(thread_id)

        if session is not None:
            session["is_running"] = False
            session["last_activity"] = time.monotonic()

def cleanup_expired_sessions():
    with session_lock:
        current_time = time.monotonic()
        expired_threads = []

        for thread_id, session in session_activity.items():
            if not session["is_running"]:
                if current_time - session["last_activity"] >= RETENTION_PERIOD:
                    expired_threads.append(thread_id)

        for thread_id in expired_threads:
            memory.delete_thread(thread_id)
            del session_activity[thread_id]

def cleanup_worker():
    while True:
        time.sleep(CLEANUP_INTERVAL)
        cleanup_expired_sessions()


cleanup_thread = None


def start_cleanup_worker():
    """Start the background cleanup thread once per process."""
    global cleanup_thread
    with session_lock:
        if cleanup_thread is None or not cleanup_thread.is_alive():
            cleanup_thread = threading.Thread(
                target=cleanup_worker,
                daemon=True,
            )
            cleanup_thread.start()
