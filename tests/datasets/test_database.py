# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule

# This file is part of MultiMolecule.

# MultiMolecule is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# MultiMolecule is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://multimolecule.danling.org/about/license-faq>.

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml
from sqlalchemy import event
from sqlalchemy.exc import DisconnectionError, OperationalError

from multimolecule.datasets.database import (
    DatabaseConfig,
    DatabaseConnection,
    close_connections,
    get_config_path,
    get_connection,
    query,
    query_dataset,
)


@pytest.fixture
def config_path(tmp_path: Path):
    path = tmp_path / "example" / "database.yaml"
    path.parent.mkdir()
    url = f"sqlite:///{tmp_path / 'example.db'}"
    path.write_text(yaml.safe_dump({"dialect": "sqlite", "url": url}), encoding="utf-8")
    with get_connection(str(path)).engine.begin() as db:
        db.exec_driver_sql("CREATE TABLE items (id INTEGER PRIMARY KEY)")
        db.exec_driver_sql("INSERT INTO items VALUES (1), (2), (3), (4)")
    yield str(path)
    close_connections()


class TestDatabaseConfig:
    def test_config_creation_with_all_fields(self, tmp_path: Path):
        config_path = tmp_path / "test_database.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "dialect": "postgresql",
                    "driver": "psycopg2",
                    "host": "localhost",
                    "database": "testdb",
                    "user": "testuser",
                    "password": "testpass",
                    "port": 5432,
                }
            ),
            encoding="utf-8",
        )

        config = DatabaseConfig.from_yaml(str(config_path))

        assert config.dialect == "postgresql"
        assert config.host == "localhost"
        assert config.database == "testdb"
        assert config.user == "testuser"
        assert config.password == "testpass"
        assert config.port == 5432

    def test_config_with_empty_password(self, tmp_path: Path):
        config_path = tmp_path / "test_database.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "dialect": "mysql",
                    "driver": "pymysql",
                    "host": "public-db.example.com",
                    "database": "publicdb",
                    "user": "readonly",
                    "password": "",
                    "port": 3306,
                }
            ),
            encoding="utf-8",
        )

        config = DatabaseConfig.from_yaml(str(config_path))

        assert config.build_url() == "mysql+pymysql://readonly:@public-db.example.com:3306/publicdb"

    def test_build_url_postgresql(self):
        config = DatabaseConfig(
            dialect="postgresql",
            driver="psycopg2",
            host="localhost",
            database="testdb",
            user="user",
            password="pass",
            port=5432,
        )

        assert config.build_url() == "postgresql+psycopg2://user:pass@localhost:5432/testdb"

    def test_build_url_mysql(self):
        config = DatabaseConfig(
            dialect="mysql",
            driver="pymysql",
            host="mysql.example.com",
            database="mydb",
            user="myuser",
            password="mypass",
            port=3306,
        )

        assert config.build_url() == "mysql+pymysql://myuser:mypass@mysql.example.com:3306/mydb"

    def test_build_url_missing_required_fields(self):
        config = DatabaseConfig(dialect="postgresql", host="localhost")

        with pytest.raises(ValueError):
            config.build_url()

    def test_direct_url_override(self):
        config = DatabaseConfig(url="postgresql://direct:url@host:5432/db", dialect="mysql", host="ignored")

        assert config.build_url() == "postgresql://direct:url@host:5432/db"

    def test_pool_config_defaults(self):
        config = DatabaseConfig(dialect="postgresql", host="localhost", database="db", user="user")

        pool_config = config.get_pool_config()

        assert pool_config["pool_size"] == 5
        assert pool_config["max_overflow"] == 10
        assert pool_config["pool_pre_ping"]

    def test_pool_config_override(self):
        config = DatabaseConfig(
            dialect="postgresql",
            host="localhost",
            database="db",
            user="user",
            pool={"pool_size": 10, "max_overflow": 20},
        )

        pool_config = config.get_pool_config()

        assert pool_config["pool_size"] == 10
        assert pool_config["max_overflow"] == 20


class TestDatabaseConnection:
    def test_connection_creation(self, config_path):
        conn = get_connection(config_path)
        assert conn.config.dialect == "sqlite"
        assert conn.test()

    @pytest.mark.parametrize(
        "clause, expected",
        [("", [1, 2, 3, 4]), ("LIMIT 0", []), ("LIMIT 3", [1, 2, 3]), ("LIMIT 3 OFFSET 1", [2, 3, 4])],
    )
    def test_pagination(self, config_path, clause, expected):
        conn = get_connection(config_path)
        result = conn.query(f"  SELECT  id FROM items ORDER BY id {clause} ; ", batch_size=2)
        assert result.to_dict("records") == [{"id": i} for i in expected]

    def test_literal_whitespace(self, config_path):
        result = query(config_path, "SELECT 'a  b' AS label;")
        assert result.label.tolist() == ["a  b"]

    def test_negative_limit(self, config_path):
        with pytest.raises(ValueError):
            query(config_path, "SELECT id FROM items LIMIT -1")

    @pytest.fixture
    def retry_connection(self, config_path, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda _: None)
        return get_connection(config_path)

    def test_retry_recovery(self, retry_connection):
        @event.listens_for(retry_connection.engine, "before_cursor_execute", once=True)
        def disconnect(*args):
            raise DisconnectionError()

        assert retry_connection.query("SELECT 42 AS id").id.tolist() == [42]

    def test_retry_exhausted(self, retry_connection):
        with pytest.raises(OperationalError):
            retry_connection.query("SELECT id FROM missing")


class TestQueryFunctions:
    def test_query(self, config_path):
        result = query(config_path, "SELECT id FROM items WHERE id > :minimum ORDER BY id", {"minimum": 1})
        pd.testing.assert_frame_equal(result, pd.DataFrame({"id": [2, 3, 4]}))

    def test_query_dataset(self, config_path, tmp_path):
        result = query_dataset(
            "example",
            "SELECT id FROM items ORDER BY id",
            datasets_root=str(tmp_path),
            filter_func=lambda rows: rows[rows.id > 2],
            batch_size=2,
        )
        pd.testing.assert_frame_equal(result, pd.DataFrame({"id": [3, 4]}))

    def test_get_config_path(self):
        assert get_config_path("test_dataset").endswith("test_dataset/database.yaml")
        assert get_config_path("test_dataset", "/custom/path") == "/custom/path/test_dataset/database.yaml"

    def test_connection_lifecycle(self, config_path, tmp_path):
        original = get_connection(config_path).config.build_url()
        other = tmp_path / "other.yaml"
        replacement = f"sqlite:///{tmp_path / 'other.db'}"
        config = yaml.safe_dump({"url": replacement})
        other.write_text(config, encoding="utf-8")
        Path(config_path).write_text(config, encoding="utf-8")

        assert get_connection(str(other)).config.build_url() == replacement
        assert get_connection(config_path).config.build_url() == original
        close_connections()
        assert get_connection(config_path).config.build_url() == replacement


class TestErrorHandling:
    def test_empty_query_validation(self, config_path):
        conn = DatabaseConnection(config_path)

        with pytest.raises(ValueError):
            conn.query("")

    def test_invalid_batch_size(self, config_path):
        conn = DatabaseConnection(config_path)

        with pytest.raises(ValueError):
            conn.query("SELECT 1", batch_size=0)

    def test_missing_config_file(self):
        with pytest.raises(FileNotFoundError):
            DatabaseConnection("/non/existent/path.yaml")
