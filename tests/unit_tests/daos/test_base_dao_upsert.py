# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""Unit tests for BaseDAO.upsert."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from superset_core.common.models import CoreModel

from superset.daos.base import BaseDAO


class _MockModel(CoreModel):
    __abstract__ = True

    def __init__(self, id: int | None = None, name: str = "test") -> None:
        self.id = id
        self.name = name


class _TestDAO(BaseDAO[_MockModel]):
    model_cls = _MockModel


class _Session(list[_MockModel]):
    commit = MagicMock()
    merge = MagicMock()


def test_upsert_creates_when_no_pk_or_keys() -> None:
    """upsert without PK or natural keys creates a new row without committing."""
    with patch("superset.daos.base.db") as mock_db:
        mock_db.session = MagicMock()
        result = _TestDAO.upsert(attributes={"name": "created"})

    assert isinstance(result, _MockModel)
    assert result.name == "created"
    mock_db.session.add.assert_called_once_with(result)
    mock_db.session.commit.assert_not_called()


def test_upsert_by_pk_inserts_when_missing() -> None:
    """upsert by PK inserts when find_by_id returns None."""
    with (
        patch("superset.daos.base.db") as mock_db,
        patch.object(_TestDAO, "find_by_id", return_value=None) as find_by_id,
    ):
        mock_db.session = MagicMock()
        result = _TestDAO.upsert(attributes={"id": 42, "name": "inserted"})

    find_by_id.assert_called_once_with(42, skip_base_filter=False)
    assert isinstance(result, _MockModel)
    assert result.id == 42
    assert result.name == "inserted"
    mock_db.session.add.assert_called_once_with(result)
    mock_db.session.commit.assert_not_called()


def test_upsert_by_pk_updates_when_found() -> None:
    """upsert by PK updates the existing row in place without committing."""
    existing = _MockModel(id=42, name="old")
    session = _Session([existing])
    session.commit = MagicMock()
    with (
        patch("superset.daos.base.db") as mock_db,
        patch.object(_TestDAO, "find_by_id", return_value=existing) as find_by_id,
    ):
        mock_db.session = session
        result = _TestDAO.upsert(
            attributes={"id": 42, "name": "updated"},
            skip_base_filter=True,
        )

    find_by_id.assert_called_once_with(42, skip_base_filter=True)
    assert result is existing
    assert existing.name == "updated"
    session.commit.assert_not_called()


def test_upsert_by_keys_inserts_when_missing() -> None:
    """upsert by natural-key columns inserts when no matching row exists."""
    with (
        patch("superset.daos.base.db") as mock_db,
        patch.object(_TestDAO, "find_one_or_none", return_value=None) as find_one,
    ):
        mock_db.session = MagicMock()
        result = _TestDAO.upsert(
            attributes={"name": "alpha"},
            keys=("name",),
        )

    find_one.assert_called_once_with(skip_base_filter=False, name="alpha")
    assert isinstance(result, _MockModel)
    assert result.name == "alpha"
    mock_db.session.add.assert_called_once_with(result)
    mock_db.session.commit.assert_not_called()


def test_upsert_by_keys_updates_when_found() -> None:
    """upsert by natural-key columns updates the matched row without committing."""
    existing = _MockModel(id=7, name="alpha")
    session = _Session([existing])
    session.commit = MagicMock()
    with (
        patch("superset.daos.base.db") as mock_db,
        patch.object(_TestDAO, "find_one_or_none", return_value=existing) as find_one,
    ):
        mock_db.session = session
        result = _TestDAO.upsert(
            attributes={"name": "alpha", "extra": "value"},
            keys=("name",),
            skip_base_filter=True,
        )

    find_one.assert_called_once_with(skip_base_filter=True, name="alpha")
    assert result is existing
    assert result.extra == "value"  # type: ignore[attr-defined]
    session.commit.assert_not_called()


def test_upsert_in_session_item_updates_directly() -> None:
    """upsert with an item already in db.session updates without re-querying."""
    existing = _MockModel(id=5, name="before")
    session = _Session([existing])
    session.commit = MagicMock()
    with (
        patch("superset.daos.base.db") as mock_db,
        patch.object(_TestDAO, "find_by_id") as find_by_id,
    ):
        mock_db.session = session
        result = _TestDAO.upsert(item=existing, attributes={"name": "after"})

    find_by_id.assert_not_called()
    assert result is existing
    assert existing.name == "after"
    session.commit.assert_not_called()


def test_upsert_detached_item_with_pk_merges_when_existing_found() -> None:
    """upsert with a detached item updates via merge when a matching row exists."""
    detached = _MockModel(id=5, name="detached")
    merged = _MockModel(id=5, name="detached")
    session = _Session()
    session.commit = MagicMock()
    session.merge = MagicMock(return_value=merged)
    with (
        patch("superset.daos.base.db") as mock_db,
        patch.object(_TestDAO, "find_by_id", return_value=_MockModel(id=5, name="old")),
    ):
        mock_db.session = session
        result = _TestDAO.upsert(item=detached)

    session.merge.assert_called_once_with(detached)
    assert result is merged
    session.commit.assert_not_called()


def test_upsert_missing_natural_key_raises_value_error() -> None:
    """upsert raises ValueError when a specified natural key is absent."""
    with patch("superset.daos.base.db") as mock_db:
        mock_db.session = MagicMock()
        with pytest.raises(ValueError, match="Missing natural-key column 'name'"):
            _TestDAO.upsert(attributes={"id": 1}, keys=("name",))
