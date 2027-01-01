"""Minimal stdlib OpenNeuro GraphQL client.

The public API does not require authentication. A bearer token can still be supplied for
private datasets when a workflow is explicitly configured to access them.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

LOGGER = logging.getLogger(__name__)
DEFAULT_ENDPOINT = "https://openneuro.org/crn/graphql"
OPENNEURO_SIGNAL_MODALITY_FACETS = ("MRI", "EEG", "MEG", "iEEG", "NIRS")

DATASETS_QUERY = """
query ListDatasets($first: Int!, $after: String, $modality: String) {
  datasets(first: $first, after: $after, modality: $modality) {
    edges {
      node {
        id
        name
        created
        public
        metadata { modalities }
        latestSnapshot {
          tag
          summary {
            modalities
            subjects
            sessions
            tasks
            totalFiles
            size
          }
        }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""

DATASET_QUERY = """
query GetDataset($datasetId: ID!) {
  dataset(id: $datasetId) {
    id
    name
    created
    public
    metadata { modalities }
    latestSnapshot {
      tag
      summary {
        modalities
        subjects
        sessions
        tasks
        totalFiles
        size
      }
    }
  }
}
"""

FILES_QUERY = """
query SnapshotFiles($datasetId: ID!, $tag: String!) {
  snapshot(datasetId: $datasetId, tag: $tag) {
    id
    tag
    files(recursive: true) {
      id
      filename
      size
      directory
      annexed
      urls
    }
  }
}
"""


class OpenNeuroError(RuntimeError):
    """OpenNeuro returned an HTTP or GraphQL error."""


@dataclass(slots=True)
class OpenNeuroClient:
    """Small retrying GraphQL client using only the Python standard library."""

    endpoint: str = DEFAULT_ENDPOINT
    token: str | None = None
    timeout: float = 60.0
    retries: int = 4
    retry_sleep: float = 2.0
    user_agent: str = "open.brain.fm/0.1 (+https://github.com/hieudoanm/open.brain.fm)"

    def graphql(self, query: str, variables: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = json.dumps({"query": query, "variables": dict(variables or {})}).encode()
        headers = {
            "content-type": "application/json",
            "accept": "application/json",
            "user-agent": self.user_agent,
        }
        if self.token:
            headers["authorization"] = f"Bearer {self.token}"
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(self.endpoint, data=body, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode())
                if errors := payload.get("errors"):
                    message = "; ".join(str(error.get("message", error)) for error in errors)
                    if data := payload.get("data"):
                        LOGGER.warning("OpenNeuro returned partial data with errors: %s", message)
                        return data
                    raise OpenNeuroError(f"OpenNeuro GraphQL error: {message}")
                return payload.get("data") or {}
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt >= self.retries:
                    break
                sleep = self.retry_sleep * (2**attempt)
                LOGGER.warning("OpenNeuro request failed (%s); retrying in %.1fs", exc, sleep)
                time.sleep(sleep)
        raise OpenNeuroError(f"OpenNeuro request failed after retries: {last_error}")

    def datasets(
        self,
        *,
        modality: str | None = None,
        page_size: int = 25,
        max_datasets: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield dataset nodes using cursor pagination.

        OpenNeuro treats a null modality like its default MRI query rather than as a union of all
        acquisition types. ``None`` therefore explicitly scans the supported signal facets and
        deduplicates overlapping multimodal datasets. Pass one facet such as ``"MRI"`` or ``"EEG"``
        to scan only that acquisition family.
        """
        if modality is not None:
            yield from self._datasets_for_modality(
                modality, page_size=page_size, max_datasets=max_datasets
            )
            return

        seen: set[str] = set()
        yielded = 0
        for facet in OPENNEURO_SIGNAL_MODALITY_FACETS:
            for node in self._datasets_for_modality(facet, page_size=page_size):
                dataset_id = str(node.get("id") or "")
                if not dataset_id or dataset_id in seen:
                    continue
                seen.add(dataset_id)
                yielded += 1
                yield node
                if max_datasets is not None and yielded >= max_datasets:
                    return

    def _datasets_for_modality(
        self,
        modality: str,
        *,
        page_size: int,
        max_datasets: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        after: str | None = None
        yielded = 0
        while True:
            first = page_size
            if max_datasets is not None:
                remaining = max_datasets - yielded
                if remaining <= 0:
                    return
                first = min(first, remaining)
            data = self.graphql(
                DATASETS_QUERY,
                {"first": first, "after": after, "modality": modality},
            )
            connection = data.get("datasets") or {}
            edges = connection.get("edges") or []
            for edge in edges:
                node = (edge or {}).get("node")
                if node:
                    yielded += 1
                    yield node
                    if max_datasets is not None and yielded >= max_datasets:
                        return
            page = connection.get("pageInfo") or {}
            if not page.get("hasNextPage"):
                return
            after = page.get("endCursor")
            if not after:
                raise OpenNeuroError("OpenNeuro pagination did not return endCursor")

    def dataset(self, dataset_id: str) -> dict[str, Any] | None:
        """Return one dataset node or None."""
        return self.graphql(DATASET_QUERY, {"datasetId": dataset_id}).get("dataset")

    def snapshot_files(self, dataset_id: str, tag: str) -> list[dict[str, Any]]:
        """Return the recursive file tree of one snapshot."""
        data = self.graphql(FILES_QUERY, {"datasetId": dataset_id, "tag": tag})
        snapshot = data.get("snapshot") or {}
        return list(snapshot.get("files") or [])
