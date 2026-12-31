"""Opt-in trace only. Reuse the same worker, NIXL agent and CUDA copy paths."""

from infer.operators.connector import NixlConnector as Normal
from infer.operators.connector import PageWorker

from .observation import ObservedReads


class ObservedWorker(PageWorker):
    reads_class = ObservedReads


class NixlConnector(Normal):
    worker_class = ObservedWorker


NixlPullConnector = NixlConnector
