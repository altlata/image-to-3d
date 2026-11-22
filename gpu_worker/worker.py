"""RQ worker entrypoint.

Loads job record, transitions queued -> running -> completed/failed,
persists timings and peak VRAM. Model is loaded once per process.
"""
# TODO(week 4)
