#!/usr/bin/env python3

r"""
Usage: supervisor.py <database_file> <input_dir> <worker_socket>

This script has two responsibilities:

  * Watch all files in a directory for tasks to give to workers, and
    store those tasks in a priority queue.

  * Listen for requests from workers and hand out tasks.

The input directory is expected to contain files conforming to the
following:

  * The name of the file must match [^.]+\.[0-9]+\.txt(\.part)?

  * The numeric part of the file name should be an integer that
    increases whenever the file is recreated (such as the current Unix
    time, but the supervisor doesn't require that).

  * The .part suffix should be present if data is still being written
    to that file. When the file is complete, it should be renamed to
    lose the .part suffix.

  * The file should consist of lines that look like

    attribute_path old_ver new_ver optional_url

    (though in reality, the supervisor only cares that there are at
    least two fields; everything past the first space is passed on
    to the workers without the supervisor getting involved).

These files are produced by fetcher processes, and are referred to
as fetcher files or fetcher runs throughout this script.

Tasks are distributed to workers using a priority-tiered fair scheduler:

  * Tier 1: Fresh or changed versioned candidates (non-updatescript entries
    whose exact (attr_path, payload) has not yet been attempted) are
    dispatched ahead of periodic polls.
  * Tier 2: Periodic updatescript polls and eligible versioned retries, with
    a fair-share reservation (1 in every 5 dispatches under Tier 1 load) so
    updatescript never starves, and versioned tie-breaking so versioned
    fetchers beat updatescript regardless of fetcher_id.
  * Exact-signature exponential backoff: When a non-updatescript
    (attr_path, payload) exits non-zero, retries back off exponentially
    (10d -> 20d -> 40d -> capped at 60d). A new/changed payload for the
    same attr_path immediately resets to Tier 1 with zero backoff.

The worker socket is a Unix stream socket that uses a line-based
protocol for communication. The following commands are expected:

    READY
    DONE <attribute_path> <exit_code>

The possible responses to either command are:

    NOJOBS
    JOB <attribute_path> <rest_of_line>

When a worker receives NOJOBS, it is expected to wait some period of
time before asking for jobs again (with READY).

When a worker receives JOB, it is expected to complete that job and
then send a new DONE request to get the next job.

This code has a unit test suite in supervisor_test.py.
"""

import asyncio
import contextlib
import functools
import hashlib
import os
import pathlib
import sqlite3
import sys
import time
from collections.abc import Callable, Generator, Iterable
from typing import (
    Concatenate,
    ParamSpec,
    Protocol,
    TextIO,
    TypeVar,
    overload,
)

import asyncinotify

P = ParamSpec("P")
S = TypeVar("S")
T = TypeVar("T")
A_co = TypeVar("A_co", covariant=True)
B_co = TypeVar("B_co", covariant=True)
StorageSelf = TypeVar("StorageSelf", bound="Storage")


class Wrapped(Protocol[A_co, B_co]):
    """Protocol for result of `functools.wraps`"""

    @property
    def __wrapped__(self) -> A_co: ...

    @property
    def __call__(self) -> B_co: ...


CurMethod = Callable[Concatenate[S, sqlite3.Cursor, P], T]
WrappedCurMethod = Wrapped[CurMethod[S, P, T], Callable[P, T]]


READY = b"READY\n"
DONE = b"DONE "
JOB = b"JOB "
NOJOBS = b"NOJOBS\n"

UPDATESCRIPT_FETCHER = "updatescript"
# Reserve 1 in every 5 dispatches (after 4 consecutive Tier 1 dispatches) for
# updatescript whenever Tier 1 is non-empty, preventing updatescript starvation.
UPDATESCRIPT_RESERVE_INTERVAL = 4
# Bounded exponential backoff for repeated identical non-updatescript failures:
# 10d -> 20d -> 40d -> capped at 60d so transient upstream fixes still recover.
BACKOFF_BASE_SECONDS = 10 * 86400
BACKOFF_MAX_SECONDS = 60 * 86400
# If a worker dies without sending DONE, allow another attempt after 12 hours.
IN_FLIGHT_EXCLUSION_SECONDS = 43200


def compute_backoff_seconds(fail_count: int) -> int:
    """Return bounded exponential backoff duration in seconds for a failure streak."""
    if fail_count <= 0:
        return 0
    exponent = min(fail_count - 1, 10)
    return min(BACKOFF_BASE_SECONDS * (1 << exponent), BACKOFF_MAX_SECONDS)


def jitter_hash(data: str) -> int:
    """
    Deterministically produce a 32-bit integer from a string, not correlated
    with the sort order of the string.

    The implementation shouldn't matter but if it ever changes, the database
    queue will need to be recreated.
    """
    h = hashlib.md5(data.encode(), usedforsecurity=False)
    return int.from_bytes(h.digest()[:4], byteorder="little", signed=True)


class Storage:
    """
    Abstracts over the database that stores the supervisor state.

    This state comprises `fetcher_runs`, `queue`, `log`, `fetchers`,
    `payload_history`, and `scheduler_state`. The `fetcher_runs` table is
    a record of the distinct fetcher files captured in the database. The
    `log` table stores the times, exit code, and last dispatched payload
    associated with each attribute path. The `payload_history` table tracks
    exact `(attr_path, payload)` attempt/failure streaks and backoff
    deadlines for non-updatescript candidates. The `queue` table stores
    fetcher file entries along with denormalized scheduling columns
    (`last_started`, `is_updatescript`, `is_attempted`, `next_retry_at`,
    `ready_at`) maintained by triggers and `enqueue`/`finish` so partial
    indexes keep `dequeue` sub-linear.
    """

    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn

    @overload
    @staticmethod
    def _cursor_method(
        fun: CurMethod[StorageSelf, P, T],
    ) -> WrappedCurMethod[StorageSelf, P, T]: ...

    @overload
    @staticmethod
    def _cursor_method(
        *,
        transaction: bool = False,
    ) -> Callable[
        [CurMethod[StorageSelf, P, T]], WrappedCurMethod[StorageSelf, P, T]
    ]: ...

    # NOTE: mypy <1.6 claims this implementation doesn't match the first
    # overload; it's wrong.
    @staticmethod
    def _cursor_method(
        fun: CurMethod[StorageSelf, P, T] | None = None,
        transaction: bool = False,
    ) -> (
        WrappedCurMethod[StorageSelf, P, T]
        | Callable[[CurMethod[StorageSelf, P, T]], WrappedCurMethod[StorageSelf, P, T]]
    ):
        def decorator(
            fun: CurMethod[StorageSelf, P, T],
        ) -> WrappedCurMethod[StorageSelf, P, T]:
            if transaction:

                def wrapper(self: StorageSelf, *args: P.args, **kwargs: P.kwargs) -> T:
                    with self._conn:
                        with contextlib.closing(self._conn.cursor()) as cur:
                            cur.execute("BEGIN IMMEDIATE")
                            return fun(self, cur, *args, **kwargs)

            else:

                def wrapper(self: StorageSelf, *args: P.args, **kwargs: P.kwargs) -> T:
                    with contextlib.closing(self._conn.cursor()) as cur:
                        return fun(self, cur, *args, **kwargs)

            return functools.wraps(fun)(wrapper)  # type: ignore

        return decorator if fun is None else decorator(fun)

    @_cursor_method
    def upgrade(self, cur: sqlite3.Cursor, version: int = 3) -> None:
        """
        Create or update the database schema.

        The database stores a version number to allow for future schema
        modifications. This function contains scripts for migrating to
        each version number from its immediate predecessor. Every script
        from the current database version to the target version is run.

        For testing purposes, the optional `version` parameter can be
        used to create a database at an earlier version of the schema.

        The `Storage` class documentation explains the current schema.
        """

        cur.execute("PRAGMA user_version")
        user_version = cur.fetchone()[0]
        if user_version < 1 <= version:
            # Here is as good a place as any: we're using backtick quotation
            # extensively in these statements as a way to protect against
            # having a token mistaken for a keyword. The standard SQL quotation
            # style for this purpose is double-quote, which SQLite supports,
            # but SQLite also interprets double-quoted identifiers as strings
            # if they are in a position where an identifier isn't expected;
            # this can suppress or obfuscate error messages when one has made a
            # syntax error. Backticks are nonstandard but used in MySQL and
            # supported by SQLite, and SQLite doesn't try to interpret
            # backtick-quoted tokens as anything other than identifiers.
            cur.executescript(
                """
                BEGIN;

                CREATE TABLE `fetchers` (
                    `fetcher_id` `integer` PRIMARY KEY AUTOINCREMENT,
                    `name` `text` NOT NULL UNIQUE
                ) STRICT;

                CREATE TABLE `fetcher_runs` (
                    `fetcher_id` `integer` NOT NULL REFERENCES `fetchers` (`fetcher_id`),
                    `run_started` `integer` NOT NULL,
                    `is_complete` `integer` NOT NULL DEFAULT 0,
                    PRIMARY KEY (`fetcher_id`, `run_started`)
                ) STRICT;

                CREATE INDEX `fetcher_run_started_index`
                ON `fetcher_runs` (`run_started`, `fetcher_id`);

                CREATE TRIGGER `fetcher_runs_delete`
                AFTER DELETE
                ON `fetcher_runs`
                BEGIN
                    DELETE FROM `fetchers`
                    WHERE `fetcher_id` = OLD.`fetcher_id`
                    AND (
                        SELECT `fetcher_id`
                        FROM `fetcher_runs`
                        WHERE `fetcher_id` = OLD.`fetcher_id`
                    ) IS NULL;
                END;

                CREATE TABLE `queue` (
                    `fetcher_id` `integer` NOT NULL,
                    `fetcher_run_started` `integer` NOT NULL,
                    `attr_path` `text` NOT NULL,
                    `payload` `text` NOT NULL,
                    `is_dequeued` `integer` NOT NULL DEFAULT 0,
                    `last_started` `integer`,
                    PRIMARY KEY (`fetcher_run_started`, `fetcher_id`, `attr_path`),
                    FOREIGN KEY (`fetcher_id`, `fetcher_run_started`)
                        REFERENCES `fetcher_runs` (`fetcher_id`, `run_started`)
                        ON DELETE CASCADE
                ) STRICT;

                CREATE INDEX `queue_order_index`
                ON `queue` (
                    `last_started` ASC,
                    `attr_path`,
                    `fetcher_id`,
                    `fetcher_run_started` DESC
                );

                CREATE INDEX `queue_attr_path_index`
                ON `queue` (`attr_path` ASC);

                CREATE TABLE `log` (
                    `attr_path` `text` PRIMARY KEY,
                    `started` `integer` NOT NULL,
                    `finished` `integer`,
                    `exit_code` `integer`
                ) STRICT, WITHOUT ROWID;

                CREATE TRIGGER `queue_insert_started`
                AFTER INSERT
                ON `queue`
                BEGIN
                    UPDATE `queue` SET
                        `last_started` = `started`
                    FROM `log`
                    WHERE
                        `log`.`attr_path` = NEW.`attr_path` AND
                        `queue`.`rowid` = NEW.`rowid`;
                END;

                CREATE TRIGGER `log_insert_started`
                AFTER INSERT
                ON `log`
                BEGIN
                    UPDATE `queue` SET
                        `last_started` = NEW.`started`
                    WHERE `queue`.`attr_path` = NEW.`attr_path`;
                END;

                CREATE TRIGGER `log_update_started`
                AFTER UPDATE OF `started`
                ON `log`
                BEGIN
                    UPDATE `queue` SET
                        `last_started` = NEW.`started`
                    WHERE `queue`.`attr_path` = NEW.`attr_path`;
                END;

                COMMIT;
                """
            )
        if user_version < 2 <= version:
            # We want to add some disorder to the initial order of packages;
            # dispatching packages that are alphabetically adjacent increases
            # the chances of parallel duplicates or getting stuck on a large
            # block of time-consuming packages.
            #
            # Unfortunately, to apply this jitter retroactively we need to
            # delete most of the rows already in the database.
            cur.executescript(
                """
                BEGIN;

                DELETE FROM `fetcher_runs`;
                DELETE FROM `log`;

                ALTER TABLE `queue`
                ADD COLUMN `order_jitter` `integer`;

                DROP INDEX `queue_order_index`;

                CREATE INDEX `queue_order_index`
                ON `queue` (
                    `last_started` ASC,
                    `order_jitter`,
                    `attr_path`,
                    `fetcher_id`,
                    `fetcher_run_started` DESC
                );

                COMMIT;
                """
            )
        if user_version < 3 <= version:
            # Additive zero-data-loss migration for priority-tiered fair
            # scheduling and exact-signature exponential backoff.
            cur.executescript(
                """
                BEGIN;

                ALTER TABLE `queue`
                ADD COLUMN `is_updatescript` `integer` NOT NULL DEFAULT 0;

                ALTER TABLE `queue`
                ADD COLUMN `is_attempted` `integer` NOT NULL DEFAULT 0;

                ALTER TABLE `queue`
                ADD COLUMN `next_retry_at` `integer` NOT NULL DEFAULT 0;

                ALTER TABLE `queue`
                ADD COLUMN `ready_at` `integer` NOT NULL DEFAULT 0;

                UPDATE `queue`
                SET
                    `is_updatescript` = CASE
                        WHEN `fetcher_id` = (
                            SELECT `fetcher_id`
                            FROM `fetchers`
                            WHERE `name` = 'updatescript'
                        ) THEN 1
                        ELSE 0
                    END,
                    `ready_at` = COALESCE(`last_started`, 0);

                ALTER TABLE `log` ADD COLUMN `payload` `text`;
                ALTER TABLE `log` ADD COLUMN `is_updatescript` `integer`;

                CREATE TABLE `payload_history` (
                    `attr_path` `text` NOT NULL,
                    `payload` `text` NOT NULL,
                    `last_finished` `integer` NOT NULL,
                    `last_exit_code` `integer` NOT NULL,
                    `fail_count` `integer` NOT NULL DEFAULT 0,
                    `next_retry_at` `integer` NOT NULL DEFAULT 0,
                    PRIMARY KEY (`attr_path`, `payload`)
                ) STRICT, WITHOUT ROWID;

                CREATE TABLE `scheduler_state` (
                    `id` `integer` PRIMARY KEY CHECK (`id` = 1),
                    `tier1_streak` `integer` NOT NULL DEFAULT 0
                ) STRICT, WITHOUT ROWID;

                INSERT INTO `scheduler_state` (`id`, `tier1_streak`)
                VALUES (1, 0);

                DROP TRIGGER `queue_insert_started`;
                DROP TRIGGER `log_insert_started`;
                DROP TRIGGER `log_update_started`;

                CREATE TRIGGER `queue_insert_started`
                AFTER INSERT
                ON `queue`
                BEGIN
                    UPDATE `queue` SET
                        `last_started` = `started`,
                        `ready_at` = MAX(`started`, `queue`.`next_retry_at`)
                    FROM `log`
                    WHERE
                        `log`.`attr_path` = NEW.`attr_path` AND
                        `queue`.`rowid` = NEW.`rowid`;
                END;

                CREATE TRIGGER `log_insert_started`
                AFTER INSERT
                ON `log`
                BEGIN
                    UPDATE `queue` SET
                        `last_started` = NEW.`started`,
                        `ready_at` = MAX(NEW.`started`, `next_retry_at`)
                    WHERE `queue`.`attr_path` = NEW.`attr_path`;
                END;

                CREATE TRIGGER `log_update_started`
                AFTER UPDATE OF `started`
                ON `log`
                BEGIN
                    UPDATE `queue` SET
                        `last_started` = NEW.`started`,
                        `ready_at` = MAX(NEW.`started`, `next_retry_at`)
                    WHERE `queue`.`attr_path` = NEW.`attr_path`;
                END;

                DROP INDEX `queue_order_index`;

                CREATE INDEX `queue_fetcher_attr_run_index`
                ON `queue` (
                    `fetcher_id`,
                    `attr_path`,
                    `fetcher_run_started` DESC
                );

                CREATE INDEX `queue_tier1_index`
                ON `queue` (
                    `last_started` ASC,
                    `order_jitter`,
                    `attr_path`,
                    `fetcher_id`,
                    `fetcher_run_started` DESC
                )
                WHERE `is_dequeued` = 0 AND `is_updatescript` = 0 AND `is_attempted` = 0;

                CREATE INDEX `queue_tier2_versioned_index`
                ON `queue` (
                    `ready_at` ASC,
                    `order_jitter`,
                    `attr_path`,
                    `fetcher_id`,
                    `fetcher_run_started` DESC
                )
                WHERE `is_dequeued` = 0 AND `is_updatescript` = 0 AND `is_attempted` = 1;

                CREATE INDEX `queue_updatescript_index`
                ON `queue` (
                    `last_started` ASC,
                    `order_jitter`,
                    `attr_path`,
                    `fetcher_id`,
                    `fetcher_run_started` DESC
                )
                WHERE `is_dequeued` = 0 AND `is_updatescript` = 1;

                PRAGMA user_version = 3;

                COMMIT;
                """
            )
            user_version = 3
        if user_version < version:
            cur.execute(f"PRAGMA user_version = {version}")

    @_cursor_method
    def get_fetcher_runs(self, cur: sqlite3.Cursor) -> dict[tuple[str, int], bool]:
        """Return a set of fetcher runs known to the database."""
        cur.execute(
            """
            SELECT `name`, `run_started`, `is_complete`
            FROM `fetchers`
            JOIN `fetcher_runs` USING (`fetcher_id`)
            """
        )
        return {(r[0], r[1]): r[2] for r in cur}

    @_cursor_method
    def delete_fetcher_run(
        self, cur: sqlite3.Cursor, fetcher: str, run_started: int
    ) -> None:
        """Delete a fetcher run and all of its queue items."""
        cur.execute(
            """
            DELETE FROM `fetcher_runs`
            WHERE `fetcher_id` = (SELECT `fetcher_id` FROM `fetchers` WHERE `name` = ?)
            AND `run_started` = ?
            """,
            (fetcher, run_started),
        )

    @_cursor_method(transaction=True)
    def delete_fetcher_runs(
        self, cur: sqlite3.Cursor, fetchers: Iterable[tuple[str, int]]
    ) -> None:
        """Delete multiple fetcher runs and their queue items."""
        for fetcher, run_started in fetchers:
            self.delete_fetcher_run.__wrapped__(self, cur, fetcher, run_started)

    @_cursor_method(transaction=True)
    def upsert_fetcher_run(
        self,
        cur: sqlite3.Cursor,
        fetcher: str,
        run_started: int,
        is_complete: bool,
    ) -> None:
        """Add or update a fetcher."""
        cur.execute("INSERT OR IGNORE INTO `fetchers` (`name`) VALUES (?)", (fetcher,))
        cur.execute(
            """
            INSERT INTO `fetcher_runs` (`fetcher_id`, `run_started`, `is_complete`)
            VALUES ((SELECT `fetcher_id` FROM `fetchers` WHERE `name` = ?), ?, ?)
            ON CONFLICT DO UPDATE SET `is_complete` = excluded.`is_complete`
            """,
            (fetcher, run_started, is_complete),
        )

    @_cursor_method(transaction=True)
    def enqueue(
        self,
        cur: sqlite3.Cursor,
        fetcher: str,
        run_started: int,
        entries: list[tuple[str, str]],
    ) -> None:
        """
        Add entries for a given fetcher to the queue.

        The same attribute paths can appear multiple times in the queue
        with different payloads, but only once per fetcher run. Fetcher
        files shouldn't contain more than one line for a given attribute
        path, but if they do, the later line overwrites the earlier one.
        """
        is_updatescript = 1 if fetcher == UPDATESCRIPT_FETCHER else 0
        cur.executemany(
            """
            INSERT INTO `queue` (
                `fetcher_id`,
                `fetcher_run_started`,
                `attr_path`,
                `payload`,
                `order_jitter`,
                `is_updatescript`,
                `is_attempted`,
                `next_retry_at`,
                `ready_at`
            )
            SELECT
                `f`.`fetcher_id`,
                ?,
                ?,
                ?,
                ?,
                ?,
                CASE WHEN ? = 0 AND `ph`.`attr_path` IS NOT NULL THEN 1 ELSE 0 END,
                CASE WHEN ? = 0 AND `ph`.`next_retry_at` IS NOT NULL THEN `ph`.`next_retry_at` ELSE 0 END,
                CASE WHEN ? = 0 AND `ph`.`next_retry_at` IS NOT NULL THEN `ph`.`next_retry_at` ELSE 0 END
            FROM `fetchers` AS `f`
            LEFT JOIN `payload_history` AS `ph`
                ON `ph`.`attr_path` = ? AND `ph`.`payload` = ?
            WHERE `f`.`name` = ?
            ON CONFLICT DO UPDATE SET
                `payload` = excluded.`payload`,
                `is_updatescript` = excluded.`is_updatescript`,
                `is_attempted` = excluded.`is_attempted`,
                `next_retry_at` = excluded.`next_retry_at`,
                `ready_at` = MAX(COALESCE(`queue`.`last_started`, 0), excluded.`next_retry_at`)
            """,
            (
                (
                    run_started,
                    a,
                    p,
                    jitter_hash(a),
                    is_updatescript,
                    is_updatescript,
                    is_updatescript,
                    is_updatescript,
                    a,
                    p,
                    fetcher,
                )
                for a, p in entries
            ),
        )

    @staticmethod
    def _pick_tier1(
        cur: sqlite3.Cursor, start_time: int
    ) -> tuple[int, str, str, int | None, int, int] | None:
        cur.execute(
            """
            SELECT
                `q`.`fetcher_id`,
                `q`.`attr_path`,
                `q`.`payload`,
                `q`.`last_started`,
                `q`.`order_jitter`,
                `q`.`is_updatescript`
            FROM `queue` AS `q`
            LEFT JOIN `log` AS `l` ON `l`.`attr_path` = `q`.`attr_path`
            WHERE `q`.`is_dequeued` = 0
              AND `q`.`is_updatescript` = 0
              AND `q`.`is_attempted` = 0
              AND (`l`.`started` IS NULL OR `l`.`finished` IS NOT NULL OR `l`.`started` + ? < ?)
              AND NOT EXISTS (
                  SELECT 1 FROM `queue` AS `q2`
                  WHERE `q2`.`fetcher_id` = `q`.`fetcher_id`
                    AND `q2`.`attr_path` = `q`.`attr_path`
                    AND `q2`.`fetcher_run_started` > `q`.`fetcher_run_started`
              )
            ORDER BY `q`.`last_started` ASC, `q`.`order_jitter`, `q`.`attr_path`, `q`.`fetcher_id`, `q`.`fetcher_run_started` DESC
            LIMIT 1
            """,
            (IN_FLIGHT_EXCLUSION_SECONDS, start_time),
        )
        return cur.fetchone()

    @staticmethod
    def _pick_tier2_versioned(
        cur: sqlite3.Cursor, start_time: int
    ) -> tuple[int, str, str, int | None, int, int] | None:
        cur.execute(
            """
            SELECT
                `q`.`fetcher_id`,
                `q`.`attr_path`,
                `q`.`payload`,
                `q`.`ready_at`,
                `q`.`order_jitter`,
                `q`.`is_updatescript`
            FROM `queue` AS `q`
            LEFT JOIN `log` AS `l` ON `l`.`attr_path` = `q`.`attr_path`
            WHERE `q`.`is_dequeued` = 0
              AND `q`.`is_updatescript` = 0
              AND `q`.`is_attempted` = 1
              AND `q`.`ready_at` <= ?
              AND (`l`.`started` IS NULL OR `l`.`finished` IS NOT NULL OR `l`.`started` + ? < ?)
              AND NOT EXISTS (
                  SELECT 1 FROM `queue` AS `q2`
                  WHERE `q2`.`fetcher_id` = `q`.`fetcher_id`
                    AND `q2`.`attr_path` = `q`.`attr_path`
                    AND `q2`.`fetcher_run_started` > `q`.`fetcher_run_started`
              )
            ORDER BY `q`.`ready_at` ASC, `q`.`order_jitter`, `q`.`attr_path`, `q`.`fetcher_id`, `q`.`fetcher_run_started` DESC
            LIMIT 1
            """,
            (start_time, IN_FLIGHT_EXCLUSION_SECONDS, start_time),
        )
        return cur.fetchone()

    @staticmethod
    def _pick_updatescript(
        cur: sqlite3.Cursor, start_time: int
    ) -> tuple[int, str, str, int | None, int, int] | None:
        cur.execute(
            """
            SELECT
                `q`.`fetcher_id`,
                `q`.`attr_path`,
                `q`.`payload`,
                `q`.`last_started`,
                `q`.`order_jitter`,
                `q`.`is_updatescript`
            FROM `queue` AS `q`
            LEFT JOIN `log` AS `l` ON `l`.`attr_path` = `q`.`attr_path`
            WHERE `q`.`is_dequeued` = 0
              AND `q`.`is_updatescript` = 1
              AND (`l`.`started` IS NULL OR `l`.`finished` IS NOT NULL OR `l`.`started` + ? < ?)
              AND NOT EXISTS (
                  SELECT 1 FROM `queue` AS `q2`
                  WHERE `q2`.`fetcher_id` = `q`.`fetcher_id`
                    AND `q2`.`attr_path` = `q`.`attr_path`
                    AND `q2`.`fetcher_run_started` > `q`.`fetcher_run_started`
              )
            ORDER BY `q`.`last_started` ASC, `q`.`order_jitter`, `q`.`attr_path`, `q`.`fetcher_id`, `q`.`fetcher_run_started` DESC
            LIMIT 1
            """,
            (IN_FLIGHT_EXCLUSION_SECONDS, start_time),
        )
        return cur.fetchone()

    @staticmethod
    def _tier2_sort_key(
        row: tuple[int, str, str, int | None, int, int],
    ) -> tuple[bool, int, int, str, int, int]:
        fetcher_id, attr_path, _payload, sort_time, order_jitter, is_updatescript = row
        # Versioned rows (is_updatescript = 0) win ties over updatescript (1)
        # regardless of fetcher_id.
        return (
            sort_time is not None,
            0 if sort_time is None else sort_time,
            order_jitter,
            attr_path,
            is_updatescript,
            fetcher_id,
        )

    @_cursor_method(transaction=True)
    def dequeue(self, cur: sqlite3.Cursor, start_time: int) -> tuple[str, str] | None:
        """
        Pull one entry from the top of the queue.

        Returns a tuple (attribute path, payload), or None if nothing is
        currently available in the queue. If an entry is dequeued, a log
        record for this entry will be marked as started as of `start_time`.

        Scheduling priority:
        1. Fair-share reservation: after `UPDATESCRIPT_RESERVE_INTERVAL`
           consecutive Tier 1 dispatches, prefer an eligible updatescript row
           so periodic polls never starve under Tier 1 bursts.
        2. Tier 1: fresh/changed non-updatescript rows (`is_attempted = 0`).
        3. Tier 2: eligible non-updatescript retries (`ready_at <= start_time`)
           and updatescript polls ordered by recency/readiness, with versioned
           fetchers winning ties over updatescript regardless of `fetcher_id`.

        Entries for an attribute path with an in-flight job are excluded for
        12 hours (`IN_FLIGHT_EXCLUSION_SECONDS`) to recover from dead workers.
        """
        cur.execute("SELECT `tier1_streak` FROM `scheduler_state` WHERE `id` = 1")
        state_row = cur.fetchone()
        tier1_streak = 0 if state_row is None else state_row[0]

        chosen: tuple[int, str, str, int | None, int, int] | None = None
        new_streak = tier1_streak

        if tier1_streak >= UPDATESCRIPT_RESERVE_INTERVAL:
            chosen = self._pick_updatescript(cur, start_time)
            if chosen is not None:
                new_streak = 0

        if chosen is None:
            chosen = self._pick_tier1(cur, start_time)
            if chosen is not None:
                new_streak = min(tier1_streak + 1, UPDATESCRIPT_RESERVE_INTERVAL)

        if chosen is None:
            cand_ver = self._pick_tier2_versioned(cur, start_time)
            cand_us = self._pick_updatescript(cur, start_time)
            if cand_ver is not None and cand_us is not None:
                chosen = (
                    cand_ver
                    if self._tier2_sort_key(cand_ver) <= self._tier2_sort_key(cand_us)
                    else cand_us
                )
            else:
                chosen = cand_ver if cand_ver is not None else cand_us
            if chosen is not None:
                new_streak = 0

        if chosen is None:
            return None

        fetcher_id, attr_path, payload, _sort_time, _jitter, is_updatescript = chosen
        cur.execute(
            """
            UPDATE `queue` SET `is_dequeued` = 1
            WHERE `fetcher_id` = ? AND `attr_path` = ?
            """,
            (fetcher_id, attr_path),
        )
        cur.execute(
            """
            INSERT INTO `log` (`attr_path`, `started`, `payload`, `is_updatescript`)
            VALUES (?, ?, ?, ?)
            ON CONFLICT DO UPDATE SET
                `started` = excluded.`started`,
                `finished` = NULL,
                `exit_code` = NULL,
                `payload` = excluded.`payload`,
                `is_updatescript` = excluded.`is_updatescript`
            """,
            (attr_path, start_time, payload, is_updatescript),
        )
        if new_streak != tier1_streak:
            cur.execute(
                "UPDATE `scheduler_state` SET `tier1_streak` = ? WHERE `id` = 1",
                (new_streak,),
            )
        return attr_path, payload

    @_cursor_method(transaction=True)
    def finish(
        self, cur: sqlite3.Cursor, attr_path: str, finish_time: int, exit_code: int
    ) -> None:
        """
        Log the completion of a dequeued entry and update exact-signature
        backoff state for non-updatescript payloads.
        """
        cur.execute(
            "SELECT `payload`, `is_updatescript` FROM `log` WHERE `attr_path` = ?",
            (attr_path,),
        )
        log_row: tuple[str | None, int | None] | None = cur.fetchone()
        cur.execute(
            "UPDATE `log` SET `finished` = ?, `exit_code` = ? WHERE `attr_path` = ?",
            (finish_time, exit_code, attr_path),
        )
        if log_row is None:
            return
        payload, is_updatescript = log_row
        if payload is None or is_updatescript != 0:
            return

        if exit_code == 0:
            fail_count = 0
            next_retry_at = 0
        else:
            cur.execute(
                """
                SELECT `fail_count` FROM `payload_history`
                WHERE `attr_path` = ? AND `payload` = ?
                """,
                (attr_path, payload),
            )
            hist_row = cur.fetchone()
            fail_count = (0 if hist_row is None else hist_row[0]) + 1
            next_retry_at = finish_time + compute_backoff_seconds(fail_count)

        cur.execute(
            """
            INSERT INTO `payload_history` (
                `attr_path`,
                `payload`,
                `last_finished`,
                `last_exit_code`,
                `fail_count`,
                `next_retry_at`
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT DO UPDATE SET
                `last_finished` = excluded.`last_finished`,
                `last_exit_code` = excluded.`last_exit_code`,
                `fail_count` = excluded.`fail_count`,
                `next_retry_at` = excluded.`next_retry_at`
            """,
            (attr_path, payload, finish_time, exit_code, fail_count, next_retry_at),
        )
        cur.execute(
            """
            UPDATE `queue`
            SET
                `is_attempted` = 1,
                `next_retry_at` = ?,
                `ready_at` = MAX(COALESCE(`last_started`, 0), ?)
            WHERE `attr_path` = ? AND `payload` = ? AND `is_updatescript` = 0
            """,
            (next_retry_at, next_retry_at, attr_path, payload),
        )


async def listen_for_workers(storage: Storage, socket_path: pathlib.Path) -> None:
    """Open a Unix stream socket and handle requests from workers."""

    async def worker_connected(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            while True:
                line = await reader.readline()
                if line == b"":
                    break
                now = int(time.time())
                do_dequeue = False
                if line == READY:
                    do_dequeue = True
                elif line.startswith(DONE):
                    parts = line.split(b" ")
                    attr_path = parts[1].decode()
                    exit_code = int(parts[2])
                    storage.finish(attr_path, now, exit_code)
                    do_dequeue = True
                else:
                    print(f"Unexpected command from worker: {line!r}")
                    break

                if do_dequeue:
                    entry = storage.dequeue(now)
                    if entry:
                        writer.write(
                            b"".join(
                                [
                                    JOB,
                                    entry[0].encode(),
                                    b" ",
                                    entry[1].encode(),
                                    b"\n",
                                ]
                            )
                        )
                    else:
                        writer.write(NOJOBS)
                    await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_unix_server(worker_connected, socket_path)
    await server.serve_forever()


class FetcherDataWatcher:
    """
    Monitors a directory containing fetcher files and syncs them to
    storage.
    """

    _dir_events = asyncinotify.Mask.CREATE | asyncinotify.Mask.DELETE
    _file_events = asyncinotify.Mask.MODIFY | asyncinotify.Mask.MOVE_SELF

    class _FileDeleted(Exception):
        """A fetcher file was deleted."""

    class _FileMoved(Exception):
        """A fetcher file was moved."""

    def __init__(
        self,
        storage: Storage,
        fetcher_data_path: pathlib.Path,
        inotify: asyncinotify.Inotify,
    ) -> None:
        self._storage = storage
        self._fetcher_data_path = fetcher_data_path
        self._inotify = inotify
        self._gtors: dict[tuple[str, int], Generator[None, None, None]] = {}

    async def watch(self) -> None:
        """Start the watcher."""

        self._inotify.add_watch(self._fetcher_data_path, self._dir_events)

        try:
            known_fetcher_runs = self._storage.get_fetcher_runs()
            for path in self._fetcher_data_path.iterdir():
                if (that := self._parse_fetcher_filename(path.name)) is None:
                    continue
                name, run_started, is_complete = that
                if not known_fetcher_runs.pop((name, run_started), False):
                    self._on_fetcher(path, name, run_started, is_complete)
            self._storage.delete_fetcher_runs(known_fetcher_runs.keys())

            async for event in self._inotify:
                if event.path is None:
                    continue
                if (that := self._parse_fetcher_filename(event.path.name)) is None:
                    continue
                name, run_started, is_complete = that
                with contextlib.suppress(KeyError):
                    match event.mask:
                        case asyncinotify.Mask.CREATE:
                            self._on_fetcher(event.path, name, run_started, is_complete)
                        case asyncinotify.Mask.DELETE:
                            if not is_complete:
                                self._close_fetcher(
                                    name, run_started, self._FileDeleted()
                                )
                            self._storage.delete_fetcher_run(name, run_started)
                        case asyncinotify.Mask.MODIFY:
                            self._gtors[(name, run_started)].send(None)
                        case asyncinotify.Mask.MOVE_SELF:
                            self._close_fetcher(name, run_started, self._FileMoved())
        finally:
            with contextlib.suppress(KeyError):
                while True:
                    self._gtors.popitem()[1].close()

    def _on_fetcher(
        self,
        path: pathlib.Path,
        name: str,
        run_started: int,
        is_complete: bool,
    ) -> None:
        watch = None
        try:
            if not is_complete:
                watch = self._inotify.add_watch(path, self._file_events)
            file = path.open(encoding="utf-8")
        except FileNotFoundError:
            return
        self._storage.upsert_fetcher_run(name, run_started, is_complete)
        gtor = self._read_fetcher_file(file, watch, name, run_started)
        gtor.send(None)
        if is_complete:
            gtor.close()
        else:
            self._gtors[(name, run_started)] = gtor

    def _close_fetcher(self, name: str, run_started: int, ex: Exception) -> None:
        with contextlib.suppress(StopIteration):
            self._gtors.pop((name, run_started)).throw(ex)

    def _parse_fetcher_filename(self, name: str) -> tuple[str, int, bool] | None:
        match name.split("."):
            case [stem, run_started, "txt", "part"]:
                return stem, int(run_started), False
            case [stem, run_started, "txt"]:
                return stem, int(run_started), True
        return None

    def _read_fetcher_file(
        self,
        file: TextIO,
        watch: asyncinotify.Watch | None,
        name: str,
        run_started: int,
    ) -> Generator[None, None, None]:
        with file:
            try:
                while True:
                    self._storage.enqueue(
                        name,
                        run_started,
                        (yield from self._read_fetcher_lines(file)),
                    )
            except self._FileDeleted:
                pass
            except self._FileMoved:
                try:
                    target_path_stat = (
                        self._fetcher_data_path / f"{name}.{run_started}.txt"
                    ).stat()
                except FileNotFoundError:
                    pass
                else:
                    if target_path_stat.st_ino == os.stat(file.fileno()).st_ino:
                        for entries in self._read_fetcher_lines(file):
                            if entries is not None:
                                self._storage.enqueue(name, run_started, entries)
                            break
                        self._storage.upsert_fetcher_run(name, run_started, True)
                        assert watch is not None
                        self._inotify.rm_watch(watch)
                        return
                self._storage.delete_fetcher_run(name, run_started)

    def _read_fetcher_lines(
        self, file: TextIO
    ) -> Generator[None, None, list[tuple[str, str]]]:
        """
        Read all available complete lines from an open fetcher file.

        This is a generator, but not one that yields each line. It will
        *return* all lines as a non-empty list. If no complete lines are
        available, however, it will yield. Calling code should reenter
        the generator when more content becomes available, or use `yield
        from` to pass that responsibility outward.
        """
        entries: list[tuple[str, str]] = []
        while True:
            cookie = file.tell()
            line = file.readline()
            if line == "" or line[-1] != "\n":
                file.seek(cookie)
                if entries:
                    return entries
                yield
                continue
            match line.strip().split(" ", maxsplit=1):
                case [attr_path, payload]:
                    entries.append((attr_path, payload))
                case _:
                    print(f"Unexpected line in {file.name!r}: {line!r}")


async def main(
    db_path: pathlib.Path,
    fetcher_data_path: pathlib.Path,
    socket_path: pathlib.Path,
) -> None:
    """Run all supervisor responsibilities."""
    fetcher_data_path.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(db_path, isolation_level=None)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        storage = Storage(conn)
        storage.upgrade()
        with asyncinotify.Inotify() as inotify:
            watcher = FetcherDataWatcher(storage, fetcher_data_path, inotify)
            await asyncio.gather(
                listen_for_workers(storage, socket_path),
                watcher.watch(),
            )


if __name__ == "__main__":
    asyncio.run(main(*[pathlib.Path(arg) for arg in sys.argv[1:4]]))
